"""THE CLEAN STAGE -- a model reads every line, and a model repairs it.

The contract under test, in the operator's own terms (2026-08-14):

  * the JUDGE is a MODEL. *"Your shim can clean a contained story but it
    won't fix the next one ... I'd rather a more intelligent LLM say 'do you
    see things acting, like a door closing? that's not dialogue'."* The
    pattern list is evidence handed to that model, never the authority;
  * only a MODEL rewrites prose, never Python. No shims, no assertions;
  * the repair THINKS -- best edit, not a strip -- and the judge re-reads it;
  * bounded retries, each TOLD what survived, then flag loudly and CONTINUE.
    Never a silent pass, never a hard stop;
  * on the fidelity lanes the author's own language cannot TRIGGER a pattern
    repair -- but the judge still reads every line.
"""
from __future__ import annotations

import json
from concurrent.futures import CancelledError
import pytest

from nodes import _otr_ledger_clean as lcl
from nodes import _otr_spoken_text_policy as policy
from nodes._otr_generation_budget import GenerationContextOverflowError


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _ledger(*texts: str, bank: str = "original") -> dict:
    """One announcer row plus one character row per supplied text."""
    lines = [{
        "line_id": "L000",
        "beat_id": "b000",
        "char_id": "announcer",
        "speaker": "ANNOUNCER",
        "speaker_role": "announcer",
        "text": "Tonight, from the lighthouse.",
    }]
    beats = [{"beat_id": "b000", "speaker": "ANNOUNCER"}]
    for i, text in enumerate(texts, start=1):
        lines.append({
            "line_id": f"L{i:03d}",
            "beat_id": f"b{i:03d}",
            "char_id": "c01",
            "speaker": "Nan Reyes",
            "speaker_role": "character",
            "text": text,
        })
        beats.append({
            "beat_id": f"b{i:03d}",
            "speaker": "Nan Reyes",
            "beat_intent": "admit the lamp has been dead for days",
        })
    return {
        "cast": [
            {"char_id": "c01", "name": "Nan Reyes"},
            {"char_id": "announcer", "name": "ANNOUNCER"},
        ],
        "beats": beats,
        "lines": lines,
        "meta": {"source_bank": bank},
    }


CLEAN_JUDGEMENT = {"segments_read": 2, "not_speech": []}


def _dirty_judgement(*quotes: str) -> dict:
    """A judgement naming one entry per bad SEGMENT, which is the point."""
    return {
        "segments_read": len(quotes) + 1,
        "not_speech": [
            {"quote": q, "why": "action"} for q in quotes
        ],
    }


class _Slot:
    """Stands in for the creative LLM slot, replying with scripted JSON.

    Replies are keyed on the LINE they are about, never on a call counter.
    The pass reads every voiced row and interleaves judge and repair calls,
    so a positional script silently answers about the wrong row -- which it
    did on the first cut of these tests, handing the announcer's row a
    verdict written for a character's.

    ``judgements`` and ``repairs`` map a fragment of the line under
    discussion to the replies for it, consumed in order. Any line with no
    entry is judged pure speech, which is what an unremarkable row is.
    """

    def __init__(self, judgements=None, repairs=None, brief="a fight over a lamp", authorizations=None):
        self.judgements = dict(judgements or {})
        self.repairs = dict(repairs or {})
        self.authorizations = dict(authorizations or {})
        self.authorization_calls = 0
        self.authorization_prompts = []
        self.brief = brief
        self.judge_calls = 0
        self.repair_calls = 0
        self.summary_calls = 0
        self.judge_prompts: "list[str]" = []
        self.repair_prompts: "list[str]" = []
        self.summary_prompts: "list[str]" = []
        self._used: "dict[tuple[str, str], int]" = {}

    @property
    def calls(self) -> int:
        return self.judge_calls + self.repair_calls

    def _reply(self, kind: str, table: dict, prompt: str, default):
        # The line under discussion is the one on the THE LINE: row, so a
        # fragment quoted back inside the story-so-far window cannot steal
        # the reply meant for the line being judged.
        subject = ""
        for line in prompt.splitlines():
            if line.startswith("THE LINE: "):
                subject = line[len("THE LINE: "):]
                break
        for fragment, replies in table.items():
            if fragment in subject:
                seen = self._used.get((kind, fragment), 0)
                self._used[(kind, fragment)] = seen + 1
                pool = list(replies)
                return pool[min(seen, len(pool) - 1)]
        return default

    def __call__(self, messages, **kwargs):
        text = (
            "\n".join(m.get("content", "") for m in messages)
            if isinstance(messages, list) else str(messages)
        )
        # THREE jobs now: the act brief runs once per arc phase before any
        # judging, so a fixture that does not know about it hands summary
        # calls the replies meant for the judge and every count drifts.
        if "In about TEN WORDS" in text:
            self.summary_prompts.append(text)
            self.summary_calls += 1
            return json.dumps({"going_on": self.brief})
        if "DO THIS, IN ORDER:" in text:
            self.judge_prompts.append(text)
            self.judge_calls += 1
            return json.dumps(
                self._reply("judge", self.judgements, text, CLEAN_JUDGEMENT))
        if "AUTHORIZE THE ORIGINAL COMPLAINT" in text:
            self.authorization_calls += 1
            self.authorization_prompts.append(text)
            return json.dumps(self._reply("authorization", self.authorizations, text,
                                          {"verdict": "unresolved", "spans": [], "reason": "No fixture authorization"}))
        self.repair_prompts.append(text)
        self.repair_calls += 1
        return json.dumps(
            self._reply("repair", self.repairs, text, {"text": "unset"}))


#: Stage business the pattern list happens to know about.
DIRTY = "(She turns from the window.) The lamp has not turned since Tuesday."
#: What a thinking repair gives back -- the action implied in the speech.
FIXED_REPLACEMENT = "I can't even look at the window."
FIXED = FIXED_REPLACEMENT + " The lamp has not turned since Tuesday."

#: THE CASE THE PATTERN LIST CANNOT SEE. "closes" is not in any verb list,
#: and never will be, because the next story invents a new one.
INVISIBLE = "The door closes behind him. I told you he would not stay."
INVISIBLE_REPLACEMENT = "He's gone."
INVISIBLE_FIXED = INVISIBLE_REPLACEMENT + " I told you he would not stay."


def _replacement_reply(*values):
    return {"replacements": [{"span_id": f"span_{i:03d}", "replacement": value}
                              for i, value in enumerate(values, 1)]}


def test_native_instruction_reaches_whole_and_partial_line_repair_prompts():
    rule = "Escribe el episodio en español."
    whole = lcl._repair_prompt(
        speaker="ANA",
        text="(suspira) Quédate.",
        complaint="1. (suspira): action",
        lines_around=[],
        language_instruction=rule,
    )
    assert whole[0]["content"].startswith(rule + "\n\n")
    assert rule in whole[1]["content"]
    assert 'Answer JSON: {"text":' in whole[1]["content"].splitlines()[-1]

    partial = lcl._repair_prompt(
        speaker="ANA",
        text="(suspira) Quédate.",
        complaint="1. (suspira): action",
        lines_around=[],
        authorized_spans=(
            lcl._RepairSpan("span_001", 0, 9, "(suspira)"),
        ),
        language_instruction=rule,
    )
    assert partial[0]["content"].startswith(rule + "\n\n")
    assert rule in partial[1]["content"]
    assert "Return JSON with a replacements LIST" in partial[1]["content"]


def test_native_instruction_reaches_f2_replacement_speech():
    original = "Step back, Ana."
    rule = "Escribe el episodio en español."
    slot = _Slot(repairs={original: [{"text": "Retrocederé."}]})
    assert lcl._f2_fix(
        slot_fn=slot,
        speaker="ANA",
        text=original,
        likely_speaker="BEA",
        why="addresses Ana by name",
        lines_around=[],
        language_instruction=rule,
    ) == "Retrocederé."
    assert slot.repair_prompts
    assert slot.repair_prompts[0].startswith(rule + "\n\n")
    assert rule in slot.repair_prompts[0]


def test_run_ledger_clean_hands_the_native_rule_to_the_spoken_source_rewrite():
    import inspect
    src = inspect.getsource(lcl.run_ledger_clean)
    call = src[src.index("rewrite_spoken_from_source("):]
    call = call[:call.index(")") + 1]
    assert "language_instruction=language_instruction" in call


def test_run_ledger_clean_threads_native_instruction_to_line_repair():
    ledger = _ledger("The door closes behind him.")
    ledger["meta"]["episode_language"] = "es"
    original = ledger["lines"][1]["text"]
    slot = _Slot(
        judgements={original: [_dirty_judgement(original)]},
        authorizations={original: [{"verdict": "whole_row_direction"}]},
        repairs={original: [{"text": "Ya se fue."}]},
    )
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert slot.repair_prompts
    assert all("Escribe el episodio en español." in prompt
               for prompt in slot.repair_prompts)


def test_whole_row_false_accusation_preserves_valid_coda_and_outer_whitespace():
    original = "  Until next time.\t"
    ledger = _ledger(original, bank="my_story")
    slot = _Slot(judgements={original: [_dirty_judgement("Until next time.")]},
                 authorizations={original: [{"verdict": "already_spoken", "reason": "This is spoken dialogue"}]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="my_story")
    assert ledger["lines"][1]["text"] == original
    assert slot.authorization_calls == 1 and slot.repair_calls == 0
    assert receipt["rows"][0]["outcome"] == "already_spoken"
    assert receipt["rows"][0]["scope"]["authorization"]["calls"][0]["error"] is None


def test_genuine_whole_row_direction_remains_convertible_after_authorization():
    original = "The door closes behind him."
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{"verdict": "whole_row_direction"}]},
                 repairs={original: [{"text": "He's gone."}]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "He's gone."
    assert receipt["rows"][0]["scope"]["mode"] == "whole"
    assert slot.authorization_calls == 1 and slot.repair_calls == 1


def test_scope_authorization_binds_once_and_reuses_bound_slot_for_repair():
    original = "Until next time."
    ledger = _ledger(original, bank="my_story")
    slot = _Slot(judgements={original: [_dirty_judgement(original)]})
    bindings, calls = [], []

    def bind(schema):
        bindings.append(schema)

        def bound(messages, **kwargs):
            calls.append(messages)
            return json.dumps({"verdict": "already_spoken",
                               "spans": None if len(calls) == 1 else []})
        return bound

    slot._otr_bind_schema = bind
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="my_story")
    assert bindings == [lcl._ScopeAuthorization]
    assert len(calls) == 2 and slot.authorization_calls == slot.repair_calls == 0
    assert ledger["lines"][1]["text"] == original
    assert "unclean_spoken_text" not in ledger["lines"][1].get("compose_flags", [])
    assert receipt["rows"][0]["outcome"] == "already_spoken"


def test_scope_binder_failure_propagates_without_unconstrained_fallback():
    original = "Until next time."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]})

    def bind(schema):
        raise RuntimeError("schema owner unavailable")

    slot._otr_bind_schema = bind
    with pytest.raises(RuntimeError, match="schema owner unavailable"):
        lcl.run_ledger_clean(_ledger(original), slot_fn=slot, bank_id="original")
    assert slot.authorization_calls == slot.repair_calls == 0


def test_whole_row_authorization_can_narrow_to_a_real_local_direction():
    original = "Stay here. (He sighs)"
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{"verdict": "localized_defect", "spans": [
                     {"quote": "(He sighs)", "start_char": 11, "end_char": len(original)}]}]},
                 repairs={original: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "Stay here. "
    assert receipt["rows"][0]["scope"]["mode"] == "partial"


def test_disjoint_repairs_preserve_all_unedited_spaces_tabs_newlines_and_punctuation():
    original = "  (He sighs)\tI won't leave;  promise.\n(He nods)  "
    expected = "  All right.\tI won't leave;  promise.\nAgreed.  "
    ledger = _ledger(original)
    slot = _Slot(repairs={"(He sighs)": [_replacement_reply("All right.", "Agreed.")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == expected
    assert len(receipt["rows"][0]["scope"]["approved_spans"]) == 2


def test_exact_pattern_spans_include_all_occurrences_without_summary_normalization():
    note = "(He\twhispers " + "very " * 15 + "quietly)"
    original = note + "\tStay.\n" + note
    findings = [item for item in policy.f1_finding_spans(original)
                if item["kind"] == "stage direction in brackets"]
    assert len(findings) == 2
    assert all(item["quote"] == note for item in findings)
    assert all(original[item["start_char"]:item["end_char"]] == note for item in findings)
    assert len(policy.f1_findings(original)[0].detail) <= 60 < len(note)
    spans = lcl._merge_repair_spans(original, [
        (item["start_char"], item["end_char"]) for item in policy.f1_finding_spans(original)])
    assert [span.quote for span in spans] == [note, note]


@pytest.mark.parametrize("with_offsets", [False, True])
def test_repeated_judge_quote_needs_the_intended_occurrence(with_offsets):
    quote = "The door closes."
    original = quote + " I wait. " + quote
    finding = {"quote": quote, "why": "direction"}
    if with_offsets:
        finding.update(start_char=original.rindex(quote), end_char=len(original))
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [{"not_speech": [finding]}]},
                 repairs={original: [_replacement_reply("It's shut.")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    if with_offsets:
        assert ledger["lines"][1]["text"] == quote + " I wait. It's shut."
        assert slot.authorization_calls == 0
    else:
        assert ledger["lines"][1]["text"] == original
        assert slot.repair_calls == 0
        assert receipt["rows"][0]["outcome"] == "unresolved"


def test_bounded_localizer_resolves_a_repeated_quote_without_authorizing_both():
    quote = "The door closes."
    original = quote + " I wait. " + quote
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [_dirty_judgement(quote)]},
                 authorizations={original: [{"verdict": "localized_defect", "spans": [
                     {"quote": quote, "start_char": original.rindex(quote), "end_char": len(original)}]}]},
                 repairs={original: [_replacement_reply("It's shut.")]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == quote + " I wait. It's shut."
    assert slot.authorization_calls == 1 and slot.repair_calls == 1


@pytest.mark.parametrize("replacements", [
    [],
    [{"span_id": "another_span", "replacement": "Hello."}],
    [{"span_id": "span_001", "replacement": "Hello."}, {"span_id": "span_001", "replacement": "Again."}],
])
def test_invalid_replacement_id_sets_never_mutate_the_row(replacements):
    ledger = _ledger(DIRTY)
    slot = _Slot(repairs={DIRTY: [{"replacements": replacements}]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == DIRTY
    assert receipt["repaired"] == receipt["improved"] == 0
    assert receipt["unclean"] == 1
    assert receipt["rows"][0]["attempts"][0]["rejection_reason"]


def test_invalid_candidate_cannot_reach_clean_or_best_progress_acceptance(monkeypatch):
    def invalid_candidate(**kwargs):
        kwargs["proposal_receipt"]["replacements"] = _replacement_reply("")["replacements"]
        return "A replacement for every word in the line."
    monkeypatch.setattr(lcl, "_call_repair", invalid_candidate)
    ledger = _ledger(DIRTY)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=_Slot(), bank_id="original")
    assert ledger["lines"][1]["text"] == DIRTY
    assert receipt["repaired"] == receipt["improved"] == 0
    assert [item["outcome"] for item in receipt["rows"][0]["attempts"]] == ["scope_rejected"] * 2


def test_retry_feedback_cannot_widen_original_scope_and_reread_sees_candidate():
    protected = "The lamp has not turned since Tuesday."
    ledger = _ledger(DIRTY)
    slot = _Slot(judgements={FIXED: [_dirty_judgement(protected)]},
                 repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == FIXED
    scope = receipt["rows"][0]["scope"]["approved_spans"]
    assert len(scope) == 1 and scope[0]["quote"] == "(She turns from the window.)"
    assert slot.repair_calls == 2 and slot.authorization_calls == 0
    rereads = [prompt for prompt in slot.judge_prompts if "THE LINE: " + FIXED in prompt]
    assert rereads and all(">>> Nan Reyes: " + FIXED in prompt for prompt in rereads)
    assert all(">>> Nan Reyes: " + DIRTY in prompt for prompt in slot.repair_prompts)


def test_conserved_row_over_two_thousand_characters_is_not_a_schema_rejection():
    suffix = "\t" + "The lantern remains lit. " * 160 + "  "
    original = "(He sighs)" + suffix
    ledger = _ledger(original)
    slot = _Slot(repairs={"(He sighs)": [_replacement_reply("All right.")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert len(original) > 2000
    assert ledger["lines"][1]["text"] == "All right." + suffix
    assert receipt["repaired"] == 1


def test_empty_local_deletion_cannot_make_the_final_spoken_row_empty():
    spans = lcl._merge_repair_spans("(He sighs) ", [(0, 10)])
    with pytest.raises(ValueError, match="final spoken row"):
        lcl._splice_replacements("(He sighs) ", spans, _replacement_reply("")["replacements"])


@pytest.mark.parametrize("job", ["judge", "authorization", "repair", "reread"])
@pytest.mark.parametrize("error_type", [RuntimeError, MemoryError, CancelledError, GenerationContextOverflowError])
def test_cleaner_jobs_do_not_swallow_real_runtime_failures(job, error_type):
    original = "The door closes behind him."
    class _FailingJob(_Slot):
        def __call__(self, messages, **kwargs):
            prompt = "\n".join(message["content"] for message in messages)
            marker = {"judge": "DO THIS, IN ORDER:",
                      "authorization": "AUTHORIZE THE ORIGINAL COMPLAINT",
                      "repair": "HOW TO EDIT", "reread": "DO THIS, IN ORDER:"}[job]
            if marker in prompt and (job != "reread" or "THE LINE: He's gone." in prompt):
                raise error_type("runtime failed")
            return super().__call__(messages, **kwargs)
    slot = _FailingJob(judgements={original: [_dirty_judgement(original)]},
                       authorizations={original: [{"verdict": "whole_row_direction"}]},
                       repairs={original: [{"text": "He's gone."}]})
    with pytest.raises(error_type, match="runtime failed"):
        lcl.run_ledger_clean(_ledger(original), slot_fn=slot, bank_id="original")


def test_malformed_reread_cannot_be_clean_or_best_progress():
    class _MalformedReread(_Slot):
        def __call__(self, messages, **kwargs):
            prompt = "\n".join(message["content"] for message in messages)
            if "DO THIS, IN ORDER:" in prompt and "THE LINE: " + INVISIBLE_FIXED in prompt:
                return '{"not_speech": false}'
            return super().__call__(messages, **kwargs)
    slot = _MalformedReread(judgements={INVISIBLE: [_dirty_judgement("The door closes behind him.")]},
                            repairs={INVISIBLE: [_replacement_reply(INVISIBLE_REPLACEMENT)]})
    ledger = _ledger(INVISIBLE)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == INVISIBLE
    assert receipt["repaired"] == receipt["improved"] == 0
    assert receipt["unclean"] == 1 and slot.repair_calls == 2
    assert lcl.UNCLEAN_COMPOSE_FLAG in ledger["lines"][1]["compose_flags"]
    assert [item["outcome"] for item in receipt["rows"][0]["attempts"]] == ["reread_unresolved"] * 2


def test_pattern_repair_gets_a_real_reread_after_initial_judge_exhaustion():
    class _MalformedInitial(_Slot):
        def __call__(self, messages, **kwargs):
            prompt = "\n".join(message["content"] for message in messages)
            if "DO THIS, IN ORDER:" in prompt and "THE LINE: " + DIRTY in prompt:
                return '{"not_speech": false}'
            return super().__call__(messages, **kwargs)
    slot = _MalformedInitial(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    ledger = _ledger(DIRTY)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == FIXED
    assert receipt["rows"][0]["scope"]["initial_judge_valid"] is False
    assert any("THE LINE: " + FIXED in prompt for prompt in slot.judge_prompts)
    assert receipt["repaired"] == 1


@pytest.mark.parametrize("note", ["(He\tsighs)", "(He whispers " + "very " * 20 + "quietly)"])
def test_pattern_display_summary_cannot_override_exact_pattern_scope(note):
    original = note + " Stay. " + note
    slot = _Slot(repairs={note: [_replacement_reply("", "")]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == " Stay. "
    assert receipt["repaired"] == 1 and slot.authorization_calls == 0
    assert [span["quote"] for span in receipt["rows"][0]["scope"]["approved_spans"]] == [note, note]


def test_pattern_and_model_findings_both_keep_their_exact_edit_scope():
    original = "(He sighs) Stay here. The door closes."
    slot = _Slot(judgements={original: [_dirty_judgement("The door closes.")]},
                 repairs={original: [_replacement_reply("", "It's shut.")]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == " Stay here. It's shut."
    assert receipt["found_by_both"] == 1 and slot.authorization_calls == 0


@pytest.mark.parametrize("quotes", [("Until next", "next time."), ("Until", "next", "time.")])
def test_collective_whole_row_complaints_cannot_bypass_authorization(quotes):
    original = "Until next time."
    slot = _Slot(judgements={original: [_dirty_judgement(*quotes)]},
                 authorizations={original: [{"verdict": "already_spoken"}]},
                 repairs={original: [_replacement_reply("That's a wrap.")]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == original
    assert slot.authorization_calls == 1 and slot.repair_calls == 0
    assert receipt["rows"][0]["outcome"] == "already_spoken"


def test_normalized_whole_row_complaint_can_authorize_a_real_direction():
    original = "He\t walks away."
    slot = _Slot(judgements={original: [_dirty_judgement("He walks away.")]},
                 authorizations={original: [{"verdict": "whole_row_direction"}]},
                 repairs={original: [{"text": "He's gone."}]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "He's gone."
    assert slot.authorization_calls == slot.repair_calls == 1


@pytest.mark.parametrize("authorization", [
    {"verdict": "rewrite_it"},
    {"verdict": "localized_defect", "spans": []},
    {"verdict": "localized_defect", "spans": [{"quote": "Until", "start_char": False, "end_char": 5}]},
    {"verdict": "localized_defect", "spans": [{"quote": "Until next"}, {"quote": "next time."}]},
    {"verdict": "already_spoken", "spans": [{"quote": "Until"}]},
])
def test_malformed_or_collectively_full_localization_keeps_the_original(authorization):
    original = "Until next time."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [authorization]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == original
    assert slot.authorization_calls == 2 and slot.repair_calls == 0
    record = receipt["rows"][0]
    assert record["outcome"] == "unresolved" and receipt["unclean"] == 1
    assert all(call["error"] for call in record["scope"]["authorization"]["calls"])


def test_an_unambiguous_quote_survives_off_by_one_offsets():
    """Wrong offsets on a quote that appears ONCE are recoverable, not malformed.

    THIS PARAMETER USED TO LIVE IN THE MALFORMED LIST ABOVE (2026-09-23) --
    `{"quote": "Until", "start_char": 1, "end_char": 6}` against "Until next
    time.", where `text[1:6]` is "ntil " and the old `_exact_interval` returned
    None, so the row came back unresolved.

    WHY IT MOVED, and it is a measurement rather than a preference. The 4060
    reported `ledger_clean` detecting five of six unclean rows and repairing
    ZERO of them across 18 model calls: the judge was finding real defects and
    every repair was being discarded here. The prompt asks a 4B model for
    zero-based character offsets, which is the one thing a small model is worst
    at, and an off-by-one threw away a quote `text.find` locates exactly.

    THE DISTINCTION THAT MAKES THIS SAFE, and the reason the rest of the
    malformed list is untouched: "Until" occurs exactly once in this line, so
    there is only one span it can mean. The model DID ground itself -- by
    quoting -- and the arithmetic added nothing. Where the quote is AMBIGUOUS
    and the offsets do not land, `_exact_interval` still declines, because then
    the offsets are the only thing that could have told us which occurrence was
    meant. And an interval is returned only when the text at it IS the quote,
    so no edit can land on a span the model did not name."""
    original = "Until next time."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{
                     "verdict": "localized_defect",
                     "spans": [{"quote": "Until", "start_char": 1,
                                "end_char": 6}]}]},
                 repairs={original: [_replacement_reply("So long")]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] != original, (
        "an off-by-one offset on a unique quote still discarded the repair")
    assert slot.repair_calls == 1


def test_partial_ambiguous_complaint_cannot_authorize_whole_row_conversion():
    original = "The door closes. Stay. The door closes."
    slot = _Slot(judgements={original: [_dirty_judgement("The door closes.")]},
                 authorizations={original: [{"verdict": "whole_row_direction"}]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == original
    assert slot.authorization_calls == 2 and slot.repair_calls == 0


def test_whole_row_localization_discards_earlier_collective_scope():
    original = "The door closes. Stay."
    slot = _Slot(judgements={original: [_dirty_judgement("The door closes.", "Stay.")]},
                 authorizations={original: [{"verdict": "localized_defect", "spans": [{"quote": "The door closes."}]}]},
                 repairs={original: [_replacement_reply("It's shut.")]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "It's shut. Stay."
    assert [span["quote"] for span in receipt["rows"][0]["scope"]["approved_spans"]] == ["The door closes."]


def test_adjacent_scopes_are_distinct_replacements():
    original = "(He sighs)(He nods) Stay."
    slot = _Slot(repairs={original: [_replacement_reply("All right.", " Agreed.")]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "All right. Agreed. Stay."
    assert len(receipt["rows"][0]["scope"]["approved_spans"]) == 2


def test_sentence_judging_preserves_second_occurrence_offsets(monkeypatch):
    quote = "The door closes."
    original = quote + " I wait. " + quote
    monkeypatch.setattr(lcl, "JUDGE_PER_SENTENCE", True)
    slot = _Slot(judgements={quote + " I wait. It's shut.": [CLEAN_JUDGEMENT],
                            quote: [CLEAN_JUDGEMENT, _dirty_judgement(quote)]},
                 repairs={original: [_replacement_reply("It's shut.")]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == quote + " I wait. It's shut."
    assert slot.authorization_calls == 0


def test_votes_on_different_occurrences_do_not_authorize_either(monkeypatch):
    quote = "The door closes."
    original = quote + " I wait. " + quote
    monkeypatch.setattr(lcl, "JUDGE_VOTES", 2)
    slot = _Slot(judgements={original: [
        {"not_speech": [{"quote": quote, "start_char": 0, "end_char": len(quote)}]},
        {"not_speech": [{"quote": quote, "start_char": original.rindex(quote), "end_char": len(original)}]},
    ]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == original
    assert slot.repair_calls == slot.authorization_calls == 0


# ---------------------------------------------------------------------------
# the judge is a model, and that is the whole point
# ---------------------------------------------------------------------------


def test_the_judge_catches_what_no_pattern_list_can():
    """"The door closes behind him" -- the operator's own example.

    No pattern in the policy fires on it. If the patterns were the authority
    this line would be read aloud on air, closing door and all.
    """
    assert not policy.f1_findings(INVISIBLE), (
        "the fixture is meant to be invisible to the pattern list")

    ledger = _ledger(INVISIBLE)
    slot = _Slot(
        judgements={INVISIBLE: [_dirty_judgement("The door closes behind him.")]},
        repairs={INVISIBLE: [_replacement_reply(INVISIBLE_REPLACEMENT)]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert ledger["lines"][1]["text"] == INVISIBLE_FIXED
    assert receipt["repaired"] == 1
    assert receipt["judge_only"] == 1, "no pattern found it; the judge did"
    assert receipt["rows"][0]["found_by"] == "judge"


def test_every_voiced_row_is_read_by_the_judge():
    """Detector-gating would mean the judge never sees the door close."""
    ledger = _ledger("I have not slept.", "The lamp is dead.")
    slot = _Slot()
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert slot.judge_calls == 3      # announcer + two character rows
    assert receipt["voiced_rows"] == 3
    assert receipt["repaired"] == 0
    assert receipt["unclean"] == 0


def test_the_patterns_are_offered_as_evidence_and_labelled_unreliable():
    ledger = _ledger(DIRTY)
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    # Select by THE LINE:, not by substring -- now that the window carries
    # the lines AFTER a row, the announcer's prompt also contains this text.
    judged = [p for p in slot.judge_prompts
              if ("THE LINE: " + DIRTY) in p][0]
    assert "crude pattern-matcher" in judged
    assert "It is often WRONG" in judged
    assert "stage direction in brackets" in judged


def test_the_patterns_still_fire_when_the_judge_misses_it():
    """A union, never a veto. The 2B model that shrugged does not get to."""
    ledger = _ledger(DIRTY)
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert receipt["pattern_only"] == 1
    assert receipt["repaired"] == 1
    assert ledger["lines"][1]["text"] == FIXED
    assert receipt["rows"][0]["found_by"] == "patterns"


def test_a_quote_that_is_not_in_this_line_is_dropped_not_refused():
    """A quote about a NEIGHBOUR must not send the repair after it.

    It is DROPPED rather than refused, and that distinction was a measured
    defect: refusing cost the structured-call ladder, and when the ladder
    exhausted the row lost its judge entirely and fell back to the pattern
    floor. On a 2B shown the surrounding lines, quoting a neighbour is
    common enough that the strict version turned the judge off on most rows.
    """
    ledger = _ledger(INVISIBLE)
    slot = _Slot(
        judgements={INVISIBLE: [{
            "segments_read": 2,
            "not_speech": [
                # about a different row entirely -- must be dropped
                {"quote": "Tonight, from the lighthouse.", "why": "action"},
                # about THIS line -- must survive in the same answer
                {"quote": "The door closes behind him.", "why": "sound"},
            ],
        }]},
        repairs={INVISIBLE: [_replacement_reply(INVISIBLE_REPLACEMENT)]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert receipt["repaired"] == 1
    quotes = [f["quote"] for f in receipt["rows"][0]["complaint"]]
    assert quotes == ["The door closes behind him."], (
        "the neighbour quote should be dropped and the real one kept")


def test_the_best_rewrite_ships_when_it_cannot_be_made_spotless():
    """Progress, not perfection -- discarding it was losing real repairs.

    Measured in the lab: an eager 2B judge finds SOMETHING on nearly every
    rewrite, so an accept-only-when-spotless loop burns the budget and then
    ships the ORIGINAL -- throwing away a rewrite that had genuinely removed
    the stage direction.
    """
    two_faults = "(He sighs) The door closes behind him. I told you."
    half_fixed = " The door closes behind him. I told you."
    ledger = _ledger(two_faults)
    slot = _Slot(
        judgements={
            two_faults: [_dirty_judgement("(He sighs)",
                                          "The door closes behind him.")],
            half_fixed: [_dirty_judgement("The door closes behind him.")],
        },
        repairs={two_faults: [_replacement_reply("", "The door closes behind him.")]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert receipt["improved"] == 1
    assert receipt["repaired"] == 0
    assert ledger["lines"][1]["text"] == half_fixed, "the better line ships"
    # Improved is not clean: the flag stays so nothing is quietly declared fixed.
    assert lcl.UNCLEAN_COMPOSE_FLAG in ledger["lines"][1]["compose_flags"]
    assert receipt["rows"][0]["outcome"] == "improved"


# ---------------------------------------------------------------------------
# EVERY segment, not just the first -- the operator's actual requirement
# ---------------------------------------------------------------------------


def test_every_non_speech_segment_in_one_line_is_named_and_repaired():
    """*"It reads the WHOLE line and looks for even SEGMENTS."*

    Measured live 2026-08-14: a single row carried a stage direction at BOTH
    ends with real dialogue between them. A judge that reports the first one
    leaves the second to be read aloud.
    """
    both_ends = (
        "(Montgomery sighs) I've already given you the reel. "
        "(Montgomery sighs again)"
    )
    fixed = "I'm tired of this. I've already given you the reel. Let it go."
    ledger = _ledger(both_ends)
    slot = _Slot(
        judgements={both_ends: [_dirty_judgement(
            "(Montgomery sighs)", "(Montgomery sighs again)")]},
        repairs={both_ends: [_replacement_reply("I'm tired of this.", "Let it go.")]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert receipt["segments_named"] == 2
    # BOTH went into ONE repair call, as a numbered checklist. A per-segment
    # loop would edit the line twice against two partial views of it.
    assert slot.repair_calls == 1
    prompt = slot.repair_prompts[0]
    assert "1. '(Montgomery sighs)'" in prompt
    assert "2. '(Montgomery sighs again)'" in prompt
    assert "every one of these must be gone" in prompt
    assert ledger["lines"][1]["text"] == fixed


# ---------------------------------------------------------------------------
# the repair
# ---------------------------------------------------------------------------


def test_the_repair_is_told_the_judge_s_own_words():
    ledger = _ledger(INVISIBLE)
    slot = _Slot(
        judgements={INVISIBLE: [_dirty_judgement("The door closes behind him.")]},
        repairs={INVISIBLE: [_replacement_reply(INVISIBLE_REPLACEMENT)]},
    )
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert "The door closes behind him." in slot.repair_prompts[0]
    assert "Never just delete and staple" in slot.repair_prompts[0]
    # The judge's own standard, restated inside the repair, so the model
    # self-checks before the judge is spent on re-reading it.
    assert "read your rewrite once" in slot.repair_prompts[0]


def test_the_repair_is_shown_the_speaker_the_beat_intent_and_the_story_so_far():
    """The window IS the fix: an edit that cannot see the moment guesses."""
    ledger = _ledger("I have not slept.", DIRTY)
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    prompt = slot.repair_prompts[0]
    assert "Nan Reyes" in prompt
    assert "I have not slept." in prompt            # the story so far
    assert "admit the lamp has been dead" in prompt  # WHERE THE STORY IS
    assert "Tonight, from the lighthouse." in prompt  # the announcer open


def test_a_repaired_row_carries_metrics_for_the_line_that_actually_ships():
    """Stale counts would describe the line this pass just replaced."""
    ledger = _ledger(DIRTY)
    ledger["lines"][1]["word_count"] = 999
    ledger["lines"][1]["char_count"] = 999
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    from nodes._otr_text_metrics import (
        canonical_char_count,
        canonical_word_count,
    )
    row = ledger["lines"][1]
    assert row["text"] == FIXED
    assert row["word_count"] == canonical_word_count(FIXED)
    assert row["char_count"] == canonical_char_count(FIXED)


def test_the_judge_reads_the_repair_back_before_it_is_accepted():
    """A repair graded more weakly than the judgement can pass by moving the
    defect somewhere the weaker check cannot see."""
    ledger = _ledger(INVISIBLE)
    walked = "He walks out. I told you he would not stay."
    slot = _Slot(
        judgements={
            INVISIBLE: [_dirty_judgement("The door closes behind him.")],
            walked: [_dirty_judgement("He walks out.")],
        },
        repairs={INVISIBLE: [_replacement_reply("He walks out."), _replacement_reply(INVISIBLE_REPLACEMENT)]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert slot.repair_calls == 2
    assert "He walks out." in slot.repair_prompts[1]
    assert "YOUR PREVIOUS ATTEMPT" in slot.repair_prompts[1]
    assert ledger["lines"][1]["text"] == INVISIBLE_FIXED
    assert receipt["repaired"] == 1


# ---------------------------------------------------------------------------
# bounded, and it never stops the render
# ---------------------------------------------------------------------------


def test_an_unfixable_row_ships_flagged_and_the_render_continues():
    ledger = _ledger(INVISIBLE)
    stubborn = INVISIBLE
    slot = _Slot(
        judgements={
            INVISIBLE: [_dirty_judgement("The door closes behind him.")],
            stubborn: [_dirty_judgement("The door closes behind him.")],
        },
        repairs={INVISIBLE: [_replacement_reply("The door closes behind him.")]},
    )
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert slot.repair_calls == 2, "bounded: it does not grind"
    # It SHIPS -- the original text, not a half-repair, and never an exception.
    assert ledger["lines"][1]["text"] == INVISIBLE
    assert lcl.UNCLEAN_COMPOSE_FLAG in ledger["lines"][1]["compose_flags"]
    assert receipt["unclean"] == 1
    assert receipt["rows"][0]["outcome"] == "unclean"


def test_a_real_provider_failure_retains_its_failure_type():
    class _Exploding:
        def __call__(self, messages, **kwargs):
            raise RuntimeError("the provider fell over")

    ledger = _ledger(DIRTY)
    with pytest.raises(RuntimeError, match="the provider fell over"):
        lcl.run_ledger_clean(ledger, slot_fn=_Exploding(), bank_id="original")
    assert ledger["lines"][1]["text"] == DIRTY


def test_python_never_edits_the_prose_itself():
    """No model, no rewrite -- the row ships flagged instead of stripped."""
    ledger = _ledger(DIRTY)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=None, bank_id="original")
    assert ledger["lines"][1]["text"] == DIRTY
    assert receipt["rows"][0]["outcome"] == "no_model"
    assert lcl.UNCLEAN_COMPOSE_FLAG in ledger["lines"][1]["compose_flags"]


def test_the_receipt_lands_on_meta_even_when_nothing_fired():
    ledger = _ledger("The lamp has not turned since Tuesday.")
    slot = _Slot()
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["meta"]["ledger_clean"]["policy"] == (
        policy.SPOKEN_TEXT_POLICY_ID)
    assert ledger["meta"]["ledger_clean"]["version"] == (
        lcl.LEDGER_CLEAN_VERSION)
    assert ledger["meta"]["ledger_clean"]["judge"] == "model"


def test_the_house_story_gets_the_spoken_source_rewrite_and_the_judge():
    """A blank My Story tells the author's own story (DEFAULT_STORY), held to
    its source like typed fields (operator, 2026-10-20) -- and still judged."""
    original = "The lamp has not turned since Tuesday."
    ledger = _ledger(original, bank="my_story")
    ledger["meta"]["my_story"] = {"house_source": True, "source_rewrites": []}
    ledger["meta"]["source_meta"] = {
        "house_source": True,
        "story_input": {"fields": {"idea": "toy boots", "characters": "",
                                   "plot": "", "setting": "", "author": ""}},
    }
    slot = _Slot()
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="my_story")
    assert receipt["source_rewrite"] is not None
    assert slot.judge_calls >= 1


# ---------------------------------------------------------------------------
# the fidelity lanes
# ---------------------------------------------------------------------------


def test_the_author_s_own_language_cannot_trigger_a_pattern_repair():
    """Fidelity outranks arc: a third person from the source is not a defect.

    The JUDGE still reads the line -- it can tell an author's sentence from a
    writer's leaked stage direction, which is exactly what a pattern cannot.
    """
    line = "She sighed, and the crown grew heavy on her brow."
    for bank in ("shakespeare", "public_domain"):
        ledger = _ledger(line, bank=bank)
        slot = _Slot()
        receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id=bank)
        assert slot.repair_calls == 0, bank
        assert ledger["lines"][1]["text"] == line, bank
        assert receipt["repaired"] == 0, bank
        assert slot.judge_calls == 2, bank   # it was still READ


def test_production_markup_is_still_a_defect_on_a_fidelity_lane():
    """No author ever wrote "MACBETH:" into a character's speech."""
    ledger = _ledger("MACBETH: Is this a dagger which I see before me?",
                     bank="shakespeare")
    fixed = " Is this a dagger which I see before me?"
    slot = _Slot(repairs={"MACBETH:": [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(
        ledger, slot_fn=slot, bank_id="shakespeare")
    assert slot.repair_calls == 1
    assert ledger["lines"][1]["text"] == fixed
    assert receipt["repaired"] == 1


def test_the_fidelity_carve_out_is_exactly_two_banks_and_only_markup():
    assert policy.FIDELITY_BANKS == {"shakespeare", "public_domain"}
    assert policy.repairable_kinds("shakespeare") == policy.MARKUP_KINDS
    assert policy.repairable_kinds("original") == {
        kind for kind, _pattern in policy.F1_PATTERNS}


# ---------------------------------------------------------------------------
# F2 is detected and reported, never repaired
# ---------------------------------------------------------------------------


def test_f2_is_reported_and_never_spends_a_repair_call():
    """A row that disagrees about who speaks is bookkeeping, not prose."""
    ledger = _ledger("The lamp has not turned since Tuesday.")
    ledger["lines"][1]["speaker"] = "Someone Else"
    slot = _Slot()
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert slot.repair_calls == 0
    assert receipt["f2_rows"] == 1
    assert receipt["f2"][0]["line_id"] == "L001"
    assert receipt["f2"][0]["findings"][0]["kind"] == (
        "row disagrees with its beat")


def test_a_row_naming_no_speaker_is_f2():
    ledger = _ledger("The lamp has not turned since Tuesday.")
    ledger["lines"][1]["speaker"] = ""
    ledger["beats"][1]["speaker"] = ""
    receipt = lcl.run_ledger_clean(ledger, slot_fn=None, bank_id="original")
    assert receipt["f2"][0]["findings"][0]["kind"] == "no speaker"


# ---------------------------------------------------------------------------
# skipped and non-voiced rows are not the clean stage's business
# ---------------------------------------------------------------------------


def test_music_and_skipped_rows_are_never_touched():
    ledger = _ledger(DIRTY)
    ledger["lines"].append({
        "line_id": "L900", "char_id": "music_open",
        "speaker_role": "music", "text": "",
    })
    ledger["lines"][1]["skip"] = True
    slot = _Slot()
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert slot.repair_calls == 0
    assert receipt["voiced_rows"] == 1     # the announcer row alone
    assert ledger["lines"][1]["text"] == DIRTY


# ---------------------------------------------------------------------------
# ONE definition of the pattern floor -- grader and pass may never diverge
# ---------------------------------------------------------------------------


def test_the_grader_imports_the_same_policy_the_clean_stage_uses():
    """If these ever diverge, a run repairs a line the grader still fails."""
    import importlib.util
    import sys
    from pathlib import Path

    view_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "otr_ledger_view.py"
    )
    spec = importlib.util.spec_from_file_location("_otr_view_probe", view_path)
    view = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: the grader defines @dataclass types, and
    # dataclasses resolves annotations through sys.modules[cls.__module__].
    sys.modules["_otr_view_probe"] = view
    try:
        spec.loader.exec_module(view)
    finally:
        sys.modules.pop("_otr_view_probe", None)

    assert view.F1_PATTERNS is policy.F1_PATTERNS
    assert view.VOICED_ROLES is policy.VOICED_ROLES
    assert view.f1_findings is policy.f1_findings


# ---------------------------------------------------------------------------
# no shims -- the operator's standing rule, enforced against the source
# ---------------------------------------------------------------------------


def test_python_owns_no_opinion_about_prose():
    """Operator 2026-08-14: *"no shims or py asserts, I only want the LLM to
    clean things up."* One write of row text, and it writes the MODEL's line.
    """
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "nodes" / "_otr_ledger_clean.py"
    ).read_text(encoding="utf-8")
    body = source.split('"""', 2)[2]  # skip the module docstring
    # CODE ONLY. The comments explain why a bare `row["text"] = ` is wrong,
    # so a naive substring search finds the very thing it is checking for.
    code = "\n".join(
        line.split("#", 1)[0] for line in body.splitlines()
    )

    assert "assert " not in code
    assert "re.sub" not in code and ".sub(" not in code
    assert '["text"] =' not in code, "text is set through the canonical owner"
    # FOUR writes now -- the spotless F1 repair, the best-effort F1
    # improvement, the confirmed F2 reattribution, and the unconfirmed one --
    # and EVERY ONE writes a string the model returned. That is the whole
    # law: Python chooses which of the model's answers to keep, and never
    # writes a word of its own.
    assert code.count("set_line_text_metrics(row,") == 4


# ---------------------------------------------------------------------------
# BLINDNESS -- the pass must actually SEE the artifacts, on the REAL shape
# ---------------------------------------------------------------------------


def _production_shaped_ledger() -> dict:
    """A ledger shaped like the WRITER LANE actually writes one.

    Measured off a live `media_archive` episode 2026-08-14: `arc_phase` and
    `beat_intent` sit on the LINE row, and the beat rows carry transport
    only. The first cut of the pass read the beat, so every prompt shipped
    with an empty act and the model judged blind on all 16 rows -- with a
    green unit suite, because the old fixtures put the fields on the beat.
    This fixture is deliberately the production shape.
    """
    return {
        "cast": [
            {"char_id": "c01", "name": "Nan Reyes"},
            {"char_id": "announcer", "name": "ANNOUNCER"},
        ],
        "beats": [
            # Transport only -- exactly what the writer lane emits.
            {"beat_id": "b001", "char_id": "announcer",
             "line_ids": ["b001"], "speaker": "ANNOUNCER",
             "scene_id": None, "shot_id": None},
            {"beat_id": "b002", "char_id": "c01",
             "line_ids": ["b002"], "speaker": "Nan Reyes",
             "scene_id": None, "shot_id": None},
            {"beat_id": "b003", "char_id": "c01",
             "line_ids": ["b003"], "speaker": "Nan Reyes",
             "scene_id": None, "shot_id": None},
        ],
        "lines": [
            {"line_id": "b001", "beat_id": "b001", "char_id": "announcer",
             "speaker": "ANNOUNCER", "speaker_role": "announcer",
             "arc_phase": "setup", "beat_intent": "open the episode",
             "text": "Tonight, from the lighthouse."},
            {"line_id": "b002", "beat_id": "b002", "char_id": "c01",
             "speaker": "Nan Reyes", "speaker_role": "character",
             "arc_phase": "rising", "beat_intent": "admit the lamp is dead",
             "text": DIRTY},
            {"line_id": "b003", "beat_id": "b003", "char_id": "c01",
             "speaker": "Nan Reyes", "speaker_role": "character",
             "arc_phase": "turn", "beat_intent": "refuse to leave",
             "text": "I am not walking down those stairs."},
        ],
        "meta": {
            "source_bank": "media_archive",
            "arc_shape": "bittersweet_parting",
            "story_contract": {"label": "expedition camp radio log"},
        },
    }


def test_the_act_is_read_from_the_line_row_where_production_puts_it():
    ledger = _production_shaped_ledger()
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="media_archive")

    judged = [p for p in slot.judge_prompts
              if ("THE LINE: " + DIRTY) in p][0]
    assert "WHERE THE STORY IS:" in judged
    assert "rising" in judged, "arc_phase never reached the prompt"
    assert "admit the lamp is dead" in judged, "beat_intent never reached it"
    # Episode-level context the writer already stamps, for free.
    assert "expedition camp radio log" in judged
    assert "bittersweet_parting" in judged
    # And the repair sees it too.
    assert "WHERE THE STORY IS:" in slot.repair_prompts[0]


def test_the_receipt_proves_what_the_model_actually_saw():
    """Operator: *"not blind due to a coding error ... a telemetry test."*

    A green suite cannot see blindness -- only a count taken off the real
    artifact can. If any of these reads 0 on a live episode, the pass was
    working blind and the ledger now says so.
    """
    ledger = _production_shaped_ledger()
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(
        ledger, slot_fn=slot, bank_id="media_archive")

    seen = receipt["context_seen"]
    assert seen["rows_with_arc_phase"] == 3
    assert seen["rows_with_beat_intent"] == 3
    assert seen["rows_with_cast_name"] == 3
    assert seen["rows_with_lines_before"] == 2   # every row but the first
    assert seen["rows_with_lines_after"] == 2    # every row but the last
    assert "expedition camp radio log" in seen["episode_context"]


def test_the_beat_row_still_works_for_the_lane_that_populates_it():
    """The codex lane DOES put these on the beat. Read the union, not one."""
    ledger = _production_shaped_ledger()
    for row in ledger["lines"]:
        row.pop("arc_phase", None)
        row.pop("beat_intent", None)
    for beat in ledger["beats"]:
        beat["arc_phase"] = "rising"
        beat["beat_intent"] = "admit the lamp is dead"

    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(
        ledger, slot_fn=slot, bank_id="media_archive")
    assert receipt["context_seen"]["rows_with_arc_phase"] == 3
    assert receipt["context_seen"]["rows_with_beat_intent"] == 3


# ---------------------------------------------------------------------------
# it may never kill a render, and it must state its cost honestly
# ---------------------------------------------------------------------------


def test_a_junk_row_in_the_lines_array_cannot_kill_the_render():
    """`run_ledger_clean` is called UNWRAPPED from the writer tail.

    The row being judged was guarded, but its NEIGHBOURS were sliced raw out
    of `lines[]` and handed to `_is_voiced`, which does `.get()`. One stray
    string or null in that array -- an older or hand-edited ledger -- would
    have raised AttributeError straight out of the pass and killed the
    episode. `otr_ledger_view.grade()` filters the same array the same way,
    so the shape is not hypothetical.
    """
    ledger = _ledger(DIRTY, "And then we left.")
    ledger["lines"].insert(1, "a stray string where a row should be")
    ledger["lines"].insert(3, None)
    ledger["beats"].append("junk beat")

    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert receipt["voiced_rows"] == 3
    assert ledger["lines"][2]["text"] == FIXED


def test_the_receipt_counts_the_briefing_calls_it_actually_spent():
    """The writer tail promises this pass states its cost honestly.

    The per-act briefing runs BEFORE the receipt used to exist, so its calls
    were real spend that never appeared in `model_calls`.
    """
    ledger = _ledger("I have not slept.")
    slot = _Slot()
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert slot.summary_calls > 0
    assert receipt["briefing_calls"] == slot.summary_calls
    assert receipt["model_calls"] >= slot.summary_calls


def test_a_row_no_model_ever_saw_is_not_counted_as_a_failed_repair():
    ledger = _ledger(DIRTY)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=None, bank_id="original")
    assert receipt["no_model"] == 1
    assert receipt["unclean"] == 0, (
        "'unclean' means a model tried and could not fix it")


def test_the_sha_check_proves_the_context_reached_the_prompt():
    """The check that catches "built it, then dropped it on the floor".

    A field COUNT cannot see this class: the string existed, it was passed
    into the builder, and the builder never rendered it. Hashing what we
    meant and looking for it in what we sent does see it.
    """
    ledger = _production_shaped_ledger()
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    receipt = lcl.run_ledger_clean(
        ledger, slot_fn=slot, bank_id="media_archive")

    verified = receipt["context_verified"]
    # A sight string and a short sha. 1 = saw it, 0 = did not.
    assert verified["sight"] == "1" * len(lcl.CONTEXT_FIELDS)
    assert verified["ok"] is True
    assert len(verified["sha"]) == 8
    assert verified["prompts"] > 0


def test_a_field_built_but_never_rendered_is_caught_and_named():
    """The literal bug this exists for, reproduced against the real checker."""
    built = [
        {"role": "system", "content": "you judge a line"},
        {"role": "user", "content": "THE LINE: I told you he would not stay."},
    ]
    landed = lcl.verify_context_landed(built, {
        "line": "I told you he would not stay.",
        # threaded into the builder, never rendered into the body
        "act": "this is the rising of the story",
    })
    assert landed["ok"] is False
    assert landed["missing"] == ["act"]
    # position 2 is `act` -- the one that did not arrive
    assert landed["sight"] == "11011", landed["sight"]


def test_the_sight_string_reads_left_to_right_in_a_fixed_order():
    """"11011" must mean the same thing in every log line, forever."""
    assert lcl.CONTEXT_FIELDS == (
        "line", "speaker", "act", "around", "complaint")

    built = [{"role": "user", "content": "THE LINE: hello there"}]
    all_there = lcl.verify_context_landed(built, {"line": "hello there"})
    assert all_there["sight"] == "11111", "a field not needed reads 1"

    lost_two = lcl.verify_context_landed(built, {
        "line": "hello there",
        "speaker": "Nan Reyes",       # built, never rendered
        "complaint": "1. '(he sighs)'",  # built, never rendered
    })
    assert lost_two["sight"] == "10110", lost_two["sight"]


def test_the_digest_is_stable_and_ignores_empty_fields():
    a = lcl.verify_context_landed(
        [{"role": "user", "content": "alpha beta"}],
        {"one": "alpha", "two": "beta", "three": ""},
    )
    b = lcl.verify_context_landed(
        [{"role": "user", "content": "alpha beta"}],
        {"one": "alpha", "two": "beta"},
    )
    assert a["sha"] == b["sha"], "an empty field must not change the digest"
    assert a["ok"] and b["ok"]


def test_the_prompt_markers_the_test_double_routes_on_are_pinned():
    """A canary for the fixture itself.

    `_Slot` routes judge / repair / briefing on two literal substrings. If a
    prompt is reworded and these drift, the suite fails in confusing ways
    somewhere else -- this test names the real cause in one line.
    """
    ledger = _ledger(DIRTY)
    slot = _Slot(repairs={DIRTY: [_replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")

    assert slot.summary_calls and slot.judge_calls and slot.repair_calls, (
        "all three job kinds must have been routed")
    assert all("In about TEN WORDS" in p for p in slot.summary_prompts)
    assert all("DO THIS, IN ORDER:" in p for p in slot.judge_prompts)
    assert not any("DO THIS, IN ORDER:" in p for p in slot.repair_prompts)


# ---------------------------------------------------------------------------
# wiring -- code that is not wired in is dead code
# ---------------------------------------------------------------------------


def test_the_clean_stage_is_wired_into_the_one_shared_producer_boundary():
    """It must run in the tail EVERY source bank reaches, and run FIRST.

    Before ``run_ledger_cleanup``, because that pass re-stamps text metrics:
    a row rewritten here has to be measured after the rewrite, not before.
    """
    from tests._support.writer_family import family_source

    # `_run_writer_tail` moved to nodes/_otr_writer_tail.py in lean-mean
    # order 9 slice 2, byte-identically; the pin follows the family.
    source = family_source()

    tail = source.split("def _run_writer_tail", 1)
    assert len(tail) == 2, "the shared writer tail has been renamed"
    body = tail[1]

    clean_at = body.find("run_ledger_clean(")
    cleanup_at = body.find("run_ledger_cleanup(")
    assert clean_at != -1, "the clean stage is not called from the tail"
    assert cleanup_at != -1
    assert clean_at < cleanup_at, (
        "the clean stage must run BEFORE the completion pass that re-stamps "
        "text metrics"
    )
    # The CREATIVE slot rewrites dialogue -- the tier that wrote the line
    # rewrites it, so the repaired line still sounds like its neighbours.
    call = body[clean_at:cleanup_at]
    assert "slot_fn=creative_generate_fn" in call


# --------------------------------------------------------------------------- #
# A replacement that says the kept speech again (2026-09-28)
# --------------------------------------------------------------------------- #
# signal_time_20260928_105643: for spans like "(low, steady tone)" the writer
# returned the REST of the line as the replacement, the splice read "I see the
# grid. I see the ledger. I see the grid. I see the ledger.", and the judge --
# which reads for stage directions, not repeats -- passed four such rows clean.

def test_the_splice_refuses_a_replacement_that_repeats_the_kept_line():
    original = "(low, steady tone) I see the grid. I see the ledger."
    spans = lcl._merge_repair_spans(original, [(0, 18)])
    with pytest.raises(ValueError, match="repeats words the line already keeps"):
        lcl._splice_replacements(original, spans,
                                 _replacement_reply("I see the grid. I see the ledger.")["replacements"])
    short = "(sighs) Fine."
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(short, lcl._merge_repair_spans(short, [(0, 7)]),
                                 _replacement_reply("Fine.")["replacements"])


def test_a_real_edit_that_shares_a_word_or_two_still_splices():
    original = "(looks at the lamp) The lamp is dead."
    spans = lcl._merge_repair_spans(original, [(0, 19)])
    got = lcl._splice_replacements(original, spans, _replacement_reply("Look at the lamp.")["replacements"])
    assert got == "Look at the lamp. The lamp is dead."
    assert lcl._splice_replacements(original, spans, _replacement_reply("")["replacements"]) \
        == " The lamp is dead."


def test_a_light_reword_of_the_kept_line_is_refused():
    """Sonnet and Composer QA on 90902989: an inserted word or a reorder slipped
    under the consecutive-run check, and a refused repair is retried with the
    refusal as feedback -- which invites exactly that reword."""
    original = "(pauses) I see the grid."
    spans = lcl._merge_repair_spans(original, [(0, 8)])
    for reword in ("I really see the grid.", "The grid, I see."):
        with pytest.raises(ValueError, match="repeats words"):
            lcl._splice_replacements(original, spans, _replacement_reply(reword)["replacements"])
    assert lcl._splice_replacements(original, spans, _replacement_reply("Hmm.")["replacements"]) \
        == "Hmm. I see the grid."


def test_a_japanese_reword_of_the_kept_line_is_refused():
    """No spaces, so a clause is one word and a one-character insertion shares
    none of them; the character pairs still see the line said twice."""
    original = "（静かに）彼は何かを見ている。"
    spans = lcl._merge_repair_spans(original, [(0, 5)])
    for reword in ("彼は今何かを見ている。", "彼は何かを見た。"):
        with pytest.raises(ValueError, match="repeats words"):
            lcl._splice_replacements(original, spans, _replacement_reply(reword)["replacements"])
    assert lcl._splice_replacements(original, spans, _replacement_reply("ふう。")["replacements"]) \
        == "ふう。彼は何かを見ている。"


def test_hindi_words_stay_whole_and_an_unrelated_repair_splices():
    """A letters-only pattern dropped the Devanagari vowel signs and cut every
    word into consonants, so unrelated Hindi lines shared "words"."""
    assert lcl._spoken_words("मैं किताब पढ़ रहा हूँ।") == ["मैं", "किताब", "पढ़", "रहा", "हूँ"]
    original = "(धीरे से) मैं किताब पढ़ रहा हूँ।"
    spans = lcl._merge_repair_spans(original, [(0, original.index(")") + 1)])
    assert lcl._splice_replacements(original, spans, _replacement_reply("हम्म।")["replacements"]) \
        == "हम्म। मैं किताब पढ़ रहा हूँ।"
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(original, spans,
                                 _replacement_reply("मैं किताब पढ़ रहा हूँ।")["replacements"])


def test_two_spans_that_split_the_kept_line_between_them_are_refused():
    """Composer QA on 90902989: each replacement alone holds too little of the
    kept speech to refuse, and together they say all of it again."""
    original = "(softly) Go (beat) home."
    spans = lcl._merge_repair_spans(original, [(0, 8), (12, 18)])
    # Refused either way: since 2026-10-16 "home" alone already reads as the
    # kept speech again to the pair rule, before the joined check runs.
    with pytest.raises(ValueError, match="repeat"):
        lcl._splice_replacements(original, spans, _replacement_reply("Go", "home")["replacements"])
    assert lcl._splice_replacements(original, spans, _replacement_reply("", "Mm.")["replacements"]) \
        == " Go Mm. home."


def test_a_repeated_line_is_refused_and_the_next_answer_is_used():
    ledger = _ledger(DIRTY)
    kept = "The lamp has not turned since Tuesday."
    slot = _Slot(repairs={DIRTY: [_replacement_reply(kept), _replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == FIXED


def test_a_light_reword_is_refused_and_the_next_answer_is_used():
    ledger = _ledger(DIRTY)
    reword = "The lamp has really not turned since Tuesday."
    slot = _Slot(repairs={DIRTY: [_replacement_reply(reword), _replacement_reply(FIXED_REPLACEMENT)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == FIXED


def test_a_model_that_only_repeats_the_line_never_ships_it_twice():
    ledger = _ledger(DIRTY)
    kept = "The lamp has not turned since Tuesday."
    slot = _Slot(repairs={DIRTY: [_replacement_reply(kept)]})
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"].count(kept) == 1


def test_the_scoped_prompt_says_the_kept_speech_is_already_kept():
    partial = lcl._repair_prompt(
        speaker="ANA", text="(sighs) I see the grid.", complaint="1. (sighs): action",
        lines_around=[], authorized_spans=(lcl._RepairSpan("span_001", 0, 7, "(sighs)"),))
    body = partial[1]["content"]
    assert "never write any of them again in a replacement" in body
    assert "keep the line roughly its original length" not in body
    whole = lcl._repair_prompt(
        speaker="ANA", text="(sighs) I see the grid.", complaint="1. (sighs): action",
        lines_around=[])
    assert "keep the line roughly its original length" in whole[1]["content"]


# --------------------------------------------------------------------------- #
# A small writer's answer in the wrong shape (2026-10-16, 47 legs, 8 GB)
# --------------------------------------------------------------------------- #
# Counted from one night of Gemma 4 E2B/E4B and Qwen3.5-4B writers: 29 repairs
# refused because the model handed back the whole cleaned line, and 41
# authorizations refused because an already_spoken verdict echoed the line in
# `spans`. The cause was the ASK: the scoped prompt carried the whole-line
# example. A read-back of whole-line answers was tried and REMOVED after three
# QA rounds kept finding new ways it split or doubled speech (panel: Codex,
# agy on Gemini 4, Muse Wonder Full -- option A). A whole-line answer is
# refused with feedback and asked again; it is never spliced in twice.

SHARP = ("(sharp, questioning whisper) Keeper, that is just interference. "
         "The barometer is stable.")
SHARP_KEPT = "Keeper, that is just interference. The barometer is stable."


def _span_of(text):
    return [(text.index("("), text.index(")") + 1)]


def test_a_whole_cleaned_line_is_refused_and_the_span_answer_that_follows_is_kept():
    ledger = _ledger(SHARP)
    slot = _Slot(judgements={SHARP: [_dirty_judgement("(sharp, questioning whisper)")]},
                 repairs={SHARP: [_replacement_reply(SHARP_KEPT), _replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == " " + SHARP_KEPT
    assert slot.repair_calls == 2
    assert receipt["rows"][0]["outcome"] == "repaired"


@pytest.mark.parametrize("answer", [
    SHARP_KEPT,
    "Keeper, that is just interference.",
    SHARP_KEPT + " " + SHARP_KEPT,
    "Listen. " + SHARP_KEPT,
])
def test_a_whole_line_answer_is_never_spliced_into_the_span(answer):
    ledger = _ledger(SHARP)
    slot = _Slot(judgements={SHARP: [_dirty_judgement("(sharp, questioning whisper)")]},
                 repairs={SHARP: [_replacement_reply(answer)]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == SHARP
    assert receipt["unclean"] == 1


@pytest.mark.parametrize("text, answer", [
    # The whole line handed back with one word bent: the old word checks let
    # every one of these splice in and say the line twice (agy/Gemini 4).
    ("I can (sigh) see the grid.", "I can't see the grid."),
    ("Wait 3 (beat) seconds.", "Wait 35 seconds."),
    ("L'(soupir)homme attend.", "L'homme attend."),
    ("등대(한숨)를 본다.", "등대를 본다."),
    ("私(ため息)行く。", "私はもう行く。"),
    ("他(低声叹气)走了。", "他叹了口气，走了。"),
    ("ฉัน(ถอนหายใจ)เห็นประภาคาร", "ฉันเห็นประภาคาร"),
    ("Keeper (sighs) stable.", "Keeper's stable."),
])
def test_the_doubled_line_guard_refuses_the_whole_line_with_one_word_bent(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


@pytest.mark.parametrize("text, answer", [
    # Fold-ins that only SHARE letters with the kept speech are edits, not repeats.
    ("(looks at the lamp) The lamp is dead.", "Look at the lamp, dear."),
    ("(stares at the light) The light failed.", "The light -- it's failing."),
])
def test_a_fold_in_that_shares_letters_still_splices(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    got = lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])
    assert got.startswith(answer)


@pytest.mark.parametrize("text, interval, answer, spoken", [
    # Markup IS the defect here, so taking it off is the edit (real French row).
    ("Une phase de test *in vivo* plus longue.", (18, 27), "in vivo",
     "Une phase de test in vivo plus longue."),
    ("(...) I see the grid.", (0, 5), "", " I see the grid."),
    ("I [really] see the grid.", (2, 10), "really", "I really see the grid."),
])
def test_removing_markup_is_an_edit_not_a_no_op(text, interval, answer, spoken):
    spans = lcl._merge_repair_spans(text, [interval])
    assert lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"]) == spoken


@pytest.mark.parametrize("answer", [
    INVISIBLE,                                        # the whole line handed back
    "The door closes behind him.",                    # the marked span as its own replacement
    "The door closes behind him. He left.",           # kept, with words added
    "Oh, the door closes behind him.",
])
def test_an_echoed_original_never_ships_as_repaired_even_past_a_lenient_reread(answer):
    """The reread is scripted CLEAN, so only the refusal can stop it."""
    ledger = _ledger(INVISIBLE)
    slot = _Slot(judgements={INVISIBLE: [_dirty_judgement("The door closes behind him."),
                                         CLEAN_JUDGEMENT]},
                 repairs={INVISIBLE: [_replacement_reply(answer)]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == INVISIBLE
    assert receipt["rows"][0]["outcome"] != "repaired"
    assert receipt["unclean"] == 1


def test_a_word_inside_a_longer_word_is_not_the_marked_span():
    assert not lcl._still_holds("He returns.", "Turns.")
    assert lcl._still_holds("Oh -- turns. Fine.", "Turns.")


def test_two_echoed_spans_are_no_edit_but_one_fixed_of_two_is_progress():
    text = "(a beat) Yes. (a long beat) No."
    spans = lcl._merge_repair_spans(text, [(0, 8), (14, 27)])
    with pytest.raises(ValueError, match="still there"):
        lcl._splice_replacements(text, spans, _replacement_reply("(a beat)", "(a long beat)")["replacements"])
    assert lcl._splice_replacements(
        text, spans, _replacement_reply("", "(a long beat)")["replacements"]) == " Yes. (a long beat) No."


GASLIGHT = ("The gaslight flickers low in the shadowed study as Lemmy and Mina "
            "Ming wrestle with a secret that threatens to consume them both.")


def test_already_spoken_with_the_whole_line_echoed_back_is_accepted():
    ledger = _ledger(GASLIGHT)
    slot = _Slot(judgements={GASLIGHT: [_dirty_judgement(GASLIGHT)]},
                 authorizations={GASLIGHT: [{
                     "verdict": "already_spoken", "spans": [{"quote": GASLIGHT}],
                     "reason": "The line is an announcement setting the scene."}]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == GASLIGHT
    assert slot.authorization_calls == 1 and slot.repair_calls == 0
    row = receipt["rows"][0]
    assert row["outcome"] == "already_spoken" and receipt["unclean"] == 0
    # The echo granted nothing and is not recorded as if it had.
    authorization = row["scope"]["authorization"]
    assert authorization["spans"] == []
    assert [span["quote"] for span in authorization["ignored_spans"]] == [GASLIGHT]


@pytest.mark.parametrize("verdict, spans", [
    ("already_spoken", [{"quote": "(sigh)"}]),                                  # occurs twice
    ("already_spoken", [{"quote": "(sigh)", "start_char": 1, "end_char": 7}]),  # off by one
    ("already_spoken", [{"quote": "a line nobody wrote"}]),                     # not in the row
    ("unresolved", [{"quote": "(sigh) Well, we leave at dawn. (sigh) Bring the lamp."}]),
])
def test_only_already_spoken_ignores_an_echo_and_only_a_whole_line_one(verdict, spans):
    original = "(sigh) Well, we leave at dawn. (sigh) Bring the lamp."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{"verdict": verdict, "spans": spans}]})
    ledger = _ledger(original)
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert slot.authorization_calls == 2
    # The contradiction is refused both times. The row's two "(sigh)" are
    # markup, so the floor still repairs them (PBUG-20261017-05).
    scope = receipt["rows"][0]["scope"]
    assert scope["authorization"]["verdict"] == "unresolved"
    assert scope["authorization"]["scope_decision"] == "markup floor (authorization exhausted)"
    assert [span["quote"] for span in scope["approved_spans"]] == ["(sigh)", "(sigh)"]


def test_whole_row_direction_still_takes_no_spans_at_all():
    original = "He walks away."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{"verdict": "whole_row_direction",
                                             "spans": [{"quote": original}]}]},
                 repairs={original: [{"text": "He's gone."}]})
    ledger = _ledger(original)
    lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="shakespeare")
    assert ledger["lines"][1]["text"] == original
    assert slot.authorization_calls == 2 and slot.repair_calls == 0


def test_scoped_prompts_show_the_shape_of_a_scoped_answer():
    spans = (lcl._RepairSpan("span_001", 0, 28, "(sharp, questioning whisper)"),)
    partial = lcl._repair_prompt(
        speaker="THE COAST WATCHMAN", text=SHARP,
        complaint="1. (sharp, questioning whisper): delivery note",
        lines_around=[], authorized_spans=spans)[1]["content"]
    # The whole-line example taught small writers to answer with the line.
    assert "There he goes -- door and all." not in partial
    assert '"replacement": ""' in partial
    whole = lcl._repair_prompt(
        speaker="THE COAST WATCHMAN", text=SHARP,
        complaint="1. (sharp, questioning whisper): delivery note",
        lines_around=[])[1]["content"]
    assert "There he goes -- door and all." in whole


def test_the_authorization_prompt_asks_for_spans_only_when_localized():
    original = "(distorted, urgent static) ...the pressure drops. the ice is coming."
    slot = _Slot(judgements={original: [_dirty_judgement(original)]},
                 authorizations={original: [{"verdict": "unresolved", "spans": []}]})
    lcl.run_ledger_clean(_ledger(original), slot_fn=slot, bank_id="original")
    prompt = slot.authorization_prompts[0]
    assert "spans: [] for any other verdict" in prompt
    assert "never the whole line" in prompt


# Sonnet QA on f74c9449.

@pytest.mark.parametrize("text, answer, spoken", [
    # A kept slice never starts inside a longer word: "OK." is not in "Look.".
    ("(sigh) OK.", "Look.", "Look. OK."),
    ("(sigh) Now.", "Oh, I know.", "Oh, I know. Now."),
    ("(he shines the lantern) A light.", "The lantern's dim.", "The lantern's dim. A light."),
    ("(points at the chart) Here.", "Look over there.", "Look over there. Here."),
])
def test_a_short_kept_word_inside_a_fold_in_is_not_the_line_again(text, answer, spoken):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    assert lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"]) == spoken


@pytest.mark.parametrize("text, answer", [
    # One word bent on a short line -- not exact containment, caught by pairs.
    ("I do (sigh) not know.", "I don't know."),
    # Curly and straight apostrophes are one character here.
    ("Je n’(soupir)ai rien.", "Je n'ai rien."),
    # Mostly the kept words again: refused, at the price of one retry.
    ("(checks the barometer) The barometer fell.", "Check the barometer."),
])
def test_a_short_line_handed_back_bent_is_refused(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


def test_the_joined_replacements_are_held_to_the_same_rule():
    """Each half alone is fine; together they are the whole line again."""
    text = "I (a) can (b) see."
    spans = lcl._merge_repair_spans(text, [(2, 5), (10, 13)])
    with pytest.raises(ValueError, match="Together the replacements repeat"):
        lcl._splice_replacements(text, spans, _replacement_reply("I can't", "see")["replacements"])


@pytest.mark.parametrize("ch", ["ສ", "ក", "က", "々", "ｶ",
                                "\U00020000", "한", "ㄱ"])
def test_the_spaceless_set_covers_the_scripts_it_names(ch):
    # Lao, Khmer, Myanmar, 々, halfwidth katakana, CJK Ext B, Hangul syllable
    # and compatibility jamo.
    assert lcl._spaceless_char(ch)


# Sonnet QA on 0291b5da -- each branch pinned on its own.

@pytest.mark.parametrize("text, answer, spoken", [
    # The period stays on a spaced kept slice, so "Quiet." is not in "Quietly".
    ("(sigh) Quiet.", "Quietly, now.", "Quietly, now. Quiet."),
    ("(sigh) Listen.", "Listening, are you?", "Listening, are you? Listen."),
    # "Look at the lamp. The lamp is dead." shares two words at the seam.
    ("(looks at the lamp) The lamp is dead.", "Look at the lamp.", "Look at the lamp. The lamp is dead."),
])
def test_ordinary_speech_near_the_kept_words_still_splices(text, answer, spoken):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    assert lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"]) == spoken


@pytest.mark.parametrize("text, answer", [
    ("(sigh) It's gone.", "It was gone."),             # "it's" read as "it"
    ("I can (sigh) see.", "I could see."),             # a short line's frame again
    ("(sigh) It is late.", "It was late."),
    ("(sigh) Let me in.", "Let him in."),
    # The words on the far side of the seam handed back (a real shipped episode).
    ("And the play (beat) continued until dawn.", "and the play settled"),
])
def test_a_short_frame_or_a_seam_said_twice_is_refused(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


def test_containment_reads_curly_and_straight_apostrophes_alike():
    assert lcl._holds_every_kept_slice("I didn't see it at all", ["I didn\u2019t ", " see it at all"])


def test_a_short_kept_slice_must_end_on_a_word_boundary():
    assert not lcl._holds_every_kept_slice("-- nothing more", ["No ", " more."])
    assert lcl._holds_every_kept_slice("I can't see the grid.", ["I can ", " see the grid."])


def test_spaceless_kept_slices_drop_their_edge_punctuation():
    assert lcl._holds_every_kept_slice("私はもう行く", ["私", "行く。"])


def test_the_receipt_counts_every_model_call_the_repair_ladder_makes():
    ledger = _ledger(SHARP)
    slot = _Slot(judgements={SHARP: [_dirty_judgement("(sharp, questioning whisper)")]},
                 repairs={SHARP: [_replacement_reply(SHARP_KEPT), _replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert receipt["model_calls"] == slot.summary_calls + slot.judge_calls + slot.repair_calls
    attempt = receipt["rows"][0]["attempts"][0]
    assert [bool(call["error"]) for call in attempt["calls"]] == [True, False]


# Sonnet QA on 7dc01e7a -- the branches its mutants walked through.

def test_the_seam_rule_reads_both_sides_of_the_span():
    # Tail side: the replacement ends with the first words after its span.
    text = "We walked (beat) to the old mill road at dawn."
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply("and walking on to the old")["replacements"])


@pytest.mark.parametrize("text, answer", [
    ("他们说，然后戏(停顿)继续了。", "然后戏停了"),
    ("彼は言った、そして劇は(間)続いた。", "そして劇は終わった"),
])
def test_the_seam_rule_counts_characters_in_a_spaceless_script(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


@pytest.mark.parametrize("text, answer, refused", [
    ("(sigh) I can see.", "You can see.", False),        # first word not shared
    ("(sigh) It is late.", "It is early.", False),       # all but one, last not shared
    ("(sigh) It is late now.", "It was late now.", True),        # 4 words, all but one
    ("(sigh) It is late now.", "It ends now.", False),           # 4 words, only two shared
    ("(sigh) It is very late now.", "It was very late now.", True),  # 5 words: the share rule
    ("(sigh) Go now.", "Go on now.", True),              # 2 words: the old run rule
])
def test_the_frame_rule_needs_first_last_and_all_but_one(text, answer, refused):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    replacements = _replacement_reply(answer)["replacements"]
    if refused:
        with pytest.raises(ValueError, match="repeats words"):
            lcl._splice_replacements(text, spans, replacements)
    else:
        lcl._splice_replacements(text, spans, replacements)


@pytest.mark.parametrize("text, spaceless", [
    ("등대를 본다.", True),         # all Hangul
    ("彼はA来た", True),            # 3 of 4 letters spaceless
    ("我们 ok", True),              # exactly half
    ("김, come home.", False),      # 1 of 9
    ("我 okay", False),             # 1 of 5
    ("我们 okay", False),           # 2 of 6: under half
])
def test_mostly_spaceless_means_at_least_half_the_letters(text, spaceless):
    assert lcl._written_without_spaces(text) is spaceless


def test_the_spaceless_pair_path_is_wired_through_the_repeat_guard():
    # Japanese kept speech takes the coverage-only pair rule ...
    assert lcl._repeats_kept_speech("彼は今", "彼は")
    # ... and a mostly-English line with one Hangul name does not: under the
    # coverage-only rule this long fold-in would read as the line again.
    assert not lcl._repeats_kept_speech(
        "come home with me and stay a good while longer", "김, come home.")


@pytest.mark.parametrize("text, answer", [
    ("ขอบคุณ (ยิ้ม) คุณหมอ", "คุณใจดีมาก"),           # Thai: 3 code points, one syllable
    ("철수야 (소리치며) 어디 있니?", "철수야!"),       # Korean is spaced; its words work
    ("我们去 Kim (停顿) 的家", "Kim 说"),               # a Latin name across a space
])
def test_the_character_seam_is_for_han_and_kana_only(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


@pytest.mark.parametrize("text, answer", [
    # Mostly Latin with one Han character: still WORD units at the seam.
    ("And the play (beat) continued 灯.", "and the play settled"),
    # Korean is spaced: its seam is read in words, and refuses a seam double.
    ("정말 나는 오늘 학교에 (웃으며) 갔다 그리고 집에 왔다", "나는 오늘 학교에 가서"),
])
def test_the_seam_unit_follows_the_script_of_the_whole_seam(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


def test_kana_punctuation_is_not_a_seam_unit():
    """The middle dot inside a katakana name is punctuation, not a unit: the
    seam reads ロミオモン on both sides and refuses the double."""
    text = "彼はロミオ・モン(間)"
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply("ロミオモンタ")["replacements"])


# The 4060 live leg on 3bf8926c (signal_lost_the_thirtyyear_echo_20261017_013200,
# Gemma 4 E2B): two rows shipped "repaired" with their first words said twice,
# because the answer was only the two words beside its span.

TRANSMISSION = ("(strained whisper) Another transmission. Just the usual hiss "
                "and the sea's complaint.")


@pytest.mark.parametrize("text, answer", [
    (TRANSMISSION, "Another transmission."),
    ("(harsh, crackling interference) Listen! There! A clear voice! It speaks of the gale!",
     "Listen! There!"),
    # One word of its own beside the two handed back (Muse Wonder Full).
    (TRANSMISSION, "Well, another transmission."),
    (TRANSMISSION, "Just another transmission."),
    ("The ship went down thirty years ago tonight. (pause)", "ago tonight."),   # the head side
    ("The ship went down thirty years ago tonight. (pause)", "ago tonight, yes."),
    ("他们说(停顿)然后戏继续了。", "然后"),                                       # Han characters
    ("他们说(停顿)然后戏继续了。", "嗯然后"),
])
def test_an_answer_that_is_little_but_the_words_beside_its_span_is_refused(text, answer):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


@pytest.mark.parametrize("text, answer, spoken", [
    # One shared word is a vocalised note, not the line said twice.
    ("(gasp) Oh, it's you!", "Oh!", "Oh! Oh, it's you!"),
    ("(echoing) Hello? Is anyone there?", "Hello?", "Hello? Hello? Is anyone there?"),
    # A word the line says elsewhere, not beside the span, still folds in.
    ("(to the Keeper) You are isolated, Keeper.", "Keeper,", "Keeper, You are isolated, Keeper."),
    # Two shared words with two of its own: ordinary speech, it splices.
    ("(points) The lamp is dead.", "Look at the lamp.", "Look at the lamp. The lamp is dead."),
])
def test_an_answer_with_words_of_its_own_still_splices(text, answer, spoken):
    spans = lcl._merge_repair_spans(text, _span_of(text))
    assert lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"]) == spoken


def test_the_neighbouring_words_answer_is_asked_again_through_the_pass():
    ledger = _ledger(TRANSMISSION)
    slot = _Slot(judgements={TRANSMISSION: [_dirty_judgement("(strained whisper)")]},
                 repairs={TRANSMISSION: [_replacement_reply("Another transmission."),
                                         _replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == (
        " Another transmission. Just the usual hiss and the sea's complaint.")
    attempt = receipt["rows"][0]["attempts"][0]
    assert [bool(call["error"]) for call in attempt["calls"]] == [True, False]


# The judge's own reason said its piece was talk (4060 legs, 2026-10-17): the
# reread refused three correct removals, and on first reads a line of pure
# dialogue was flagged unclean.

def _judgement(*pieces):
    """A judge reply naming each (quote, why) piece."""
    return {"segments_read": len(pieces) + 1,
            "not_speech": [{"quote": quote, "why": why} for quote, why in pieces]}


@pytest.mark.parametrize("note, speech, why", [
    ("(voice cracking)",
     "No. I see the lamp. I see the glass. It is just the storm tonight.", "dialogue"),
    ("(louder, more insistent)",
     "The signal is strong! The warning is real! The water will rise!", "spoken dialogue"),
    ("(a sudden, overwhelming burst of white noise)",
     "Believe the signal! Believe the future!", "spoken word"),
])
def test_a_reread_entry_that_calls_its_piece_talk_does_not_refuse_the_repair(note, speech, why):
    original = f"{note} {speech}"
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [_judgement((note, "delivery note"))],
                             speech: [_judgement((speech, why))]},
                 repairs={original: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == " " + speech
    assert receipt["repaired"] == 1 and slot.repair_calls == 1
    assert any("THE LINE:  " + speech in prompt for prompt in slot.judge_prompts)


def test_a_first_read_of_pure_talk_labelled_speech_sends_nothing_to_repair():
    text = "We have to open them. Three."
    ledger = _ledger(text)
    slot = _Slot(judgements={text: [_judgement(("We have to open them.", "speech"),
                                               ("Three.", "speech"))]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == text
    assert receipt["rows"] == [] and receipt["unclean"] == 0
    assert slot.repair_calls == 0 and slot.authorization_calls == 0
    assert lcl.UNCLEAN_COMPOSE_FLAG not in (ledger["lines"][1].get("compose_flags") or [])


def test_a_talk_labelled_sibling_cannot_widen_a_real_finding_to_the_whole_row():
    """Kept, the talk piece and the real one would cover the row together and
    send it to whole-row authorization; dropped, the real one is repaired."""
    text = "(sighs) I can't do this."
    ledger = _ledger(text)
    slot = _Slot(judgements={text: [_judgement(("(sighs)", "action"),
                                               ("I can't do this.", "dialogue"))]},
                 repairs={text: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert slot.authorization_calls == 0
    assert [span["quote"] for span in receipt["rows"][0]["scope"]["approved_spans"]] == ["(sighs)"]
    assert ledger["lines"][1]["text"] == " I can't do this."


@pytest.mark.parametrize("quote, why, talk", [
    ("No. I see the lamp.", "dialogue", True),
    ("No. I see the lamp.", "spoken word", True),
    ("No. I see the lamp.", "Spoken dialogue.", True),
    ("No. I see the lamp.", "just normal speech", True),
    ("No. I see the lamp.", "not speech", False),
    ("No. I see the lamp.", "non-speech", False),
    ("No. I see the lamp.", "quoted speech", False),
    ("No. I see the lamp.", "speech attribution", False),
    ("No. I see the lamp.", "speaker label", False),
    ("No. I see the lamp.", "delivery note", False),
    ("No. I see the lamp.", "talking", False),
    ("No. I see the lamp.", "", False),
    ("(talking fast)", "talk", False),               # brackets: a pattern sees it
    ("MARY: Leave!", "character dialogue", False),    # a speaker label
    ("Go, he said.", "dialogue", False),              # an attribution verb
])
def test_only_a_reason_of_talk_words_with_nothing_a_pattern_sees_is_talk(quote, why, talk):
    assert lcl._labels_itself_talk(quote, why) is talk


# A whole-row complaint the model answered already_spoken cleared a row that
# still held a bracketed direction (4060 legs x1c and x1d, 2026-10-17, b4).

WHISPER = ("(whispering) What nonsense is that? It’s just interference. "
           "Old wires playing tricks.")


def test_already_spoken_cannot_clear_a_bracketed_direction():
    ledger = _ledger(WHISPER)
    slot = _Slot(judgements={WHISPER: [_judgement((WHISPER, "delivery note"))]},
                 authorizations={WHISPER: [{"verdict": "already_spoken",
                                            "spans": [{"quote": WHISPER}]}]},
                 repairs={WHISPER: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == (
        " What nonsense is that? It’s just interference. Old wires playing tricks.")
    row = receipt["rows"][0]
    assert row["outcome"] == "repaired" and slot.authorization_calls == 1
    authorization = row["scope"]["authorization"]
    assert authorization["verdict"] == "already_spoken"
    assert authorization["scope_decision"] == "markup floor (verdict already_spoken)"
    assert authorization["markup_floor"] == ["(whispering)"]
    assert [span["quote"] for span in row["scope"]["approved_spans"]] == ["(whispering)"]


@pytest.mark.parametrize("authorization, decision", [
    ({"verdict": "unresolved", "spans": []}, "markup floor (verdict unresolved)"),
    # Refused twice: a localized span that is the whole line.
    ({"verdict": "localized_defect", "spans": [{"quote": WHISPER}]},
     "markup floor (authorization exhausted)"),
])
def test_the_markup_floor_holds_when_the_model_localizes_nothing(authorization, decision):
    ledger = _ledger(WHISPER)
    slot = _Slot(judgements={WHISPER: [_judgement((WHISPER, "delivery note"))]},
                 authorizations={WHISPER: [authorization]},
                 repairs={WHISPER: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    row = receipt["rows"][0]
    assert row["scope"]["authorization"]["scope_decision"] == decision
    assert row["outcome"] == "repaired"
    assert ledger["lines"][1]["text"].startswith(" What nonsense")


def test_the_markup_floor_joins_a_localized_answer():
    text = "(whispering) Stay here. The door closes."
    slot = _Slot(judgements={text: [_judgement((text, "scene report"))]},
                 authorizations={text: [{"verdict": "localized_defect",
                                         "spans": [{"quote": "The door closes."}]}]},
                 repairs={text: [_replacement_reply("", "")]})
    receipt = lcl.run_ledger_clean(_ledger(text), slot_fn=slot, bank_id="original")
    scope = receipt["rows"][0]["scope"]
    assert [span["quote"] for span in scope["approved_spans"]] == ["(whispering)", "The door closes."]
    assert scope["authorization"]["scope_decision"] == "markup floor (joined the localized scope)"


def test_the_markup_floor_never_makes_a_whole_row_edit_nobody_authorized():
    text = "(whispering) Stay."
    slot = _Slot(judgements={text: [_judgement((text, "delivery note"))]},
                 authorizations={text: [{"verdict": "localized_defect",
                                         "spans": [{"quote": "Stay."}]}]},
                 repairs={text: [_replacement_reply("Wait.")]})
    receipt = lcl.run_ledger_clean(_ledger(text), slot_fn=slot, bank_id="original")
    scope = receipt["rows"][0]["scope"]
    assert [span["quote"] for span in scope["approved_spans"]] == ["Stay."]
    assert "scope_decision" not in scope["authorization"]


@pytest.mark.parametrize("text", [
    "(He sighs heavily.)",          # markup that IS the row: whole_row_direction's job
    "Stay, he said, stay here.",    # a language kind (attribution verb) gets no floor
])
def test_already_spoken_still_clears_a_row_with_no_markup_floor(text):
    slot = _Slot(judgements={text: [_judgement((text, "delivery note"))]},
                 authorizations={text: [{"verdict": "already_spoken", "spans": []}]})
    receipt = lcl.run_ledger_clean(_ledger(text), slot_fn=slot, bank_id="original")
    row = receipt["rows"][0]
    assert row["outcome"] == "already_spoken" and slot.repair_calls == 0
    assert "scope_decision" not in row["scope"]["authorization"]


def test_a_localized_span_that_already_holds_the_floor_records_no_join():
    text = "(whispering) What nonsense is that? It's just interference."
    slot = _Slot(judgements={text: [_judgement((text, "delivery note"))]},
                 authorizations={text: [{"verdict": "localized_defect",
                                         "spans": [{"quote": "(whispering) What nonsense is that?"}]}]},
                 repairs={text: [_replacement_reply("")]})
    receipt = lcl.run_ledger_clean(_ledger(text), slot_fn=slot, bank_id="original")
    scope = receipt["rows"][0]["scope"]
    assert [span["quote"] for span in scope["approved_spans"]] == ["(whispering) What nonsense is that?"]
    assert "scope_decision" not in scope["authorization"]


def test_a_reread_with_every_entry_dropped_still_sees_a_pattern_left_behind():
    """Dropping the talk-labelled entry leaves the reread to the patterns: a
    new bracket the writer swapped in (as b5 and b7 did live) is still dirty."""
    original = "(sighs) Stay here."
    swapped = "(quietly) Stay here."
    ledger = _ledger(original)
    slot = _Slot(judgements={original: [_judgement(("(sighs)", "action"))],
                             swapped: [_judgement(("Stay here.", "dialogue"))]},
                 repairs={original: [_replacement_reply("(quietly)"), _replacement_reply("")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    first = receipt["rows"][0]["attempts"][0]
    assert first["outcome"] == "still_dirty"
    assert [item["quote"] for item in first["remaining"]] == ["(quietly)"]


# r7b on 8c77ca45 (signal_lost_the_fogs_whisper_20261017_153106): the pattern
# scoped "whispers" and the writer answered with a sentence the line already
# says; it shipped "...it The sea remembers. what the light cannot reach."

SEA = "The sea remembers. And sometimes, it whispers what the light cannot reach."


def _span_of_word(text, word):
    start = text.index(word)
    return [(start, start + len(word))]


@pytest.mark.parametrize("text, word, answer", [
    (SEA, "whispers", "The sea remembers."),
    (SEA, "remembers", "what the light"),                         # a run from the far side
    ("I told you twice. Now (sighs) listen to me.", "(sighs)", "I told you"),
])
def test_an_answer_that_is_only_a_run_the_line_says_is_refused_anywhere(text, word, answer):
    spans = lcl._merge_repair_spans(text, _span_of_word(text, word))
    with pytest.raises(ValueError, match="repeats words"):
        lcl._splice_replacements(text, spans, _replacement_reply(answer)["replacements"])


@pytest.mark.parametrize("text, word, answer, spoken", [
    # Two words away from the span: ordinary ("No, no." with the phrase said later).
    ("Stop it. (sighs) Go home. No, no, not again.", "(sighs)", "No, no.",
     "Stop it. No, no. Go home. No, no, not again."),
    # Three words that share only two with the line have words of their own.
    (SEA, "whispers", "calls the sea",
     "The sea remembers. And sometimes, it calls the sea what the light cannot reach."),
    # Another span's neighbours are not a run anybody says while that span
    # keeps words: "here for me" straddles (b), which is answered "softly".
    ("Go now (a) and wait here (b) for me always.", None, ("here for me", "softly"),
     "Go now here for me and wait here softly for me always."),
])
def test_an_answer_with_words_of_its_own_or_only_two_still_splices(text, word, answer, spoken):
    if word is None:
        spans = lcl._merge_repair_spans(text, [(7, 10), (25, 28)])
        replies = _replacement_reply(*answer)["replacements"]
    else:
        spans = lcl._merge_repair_spans(text, _span_of_word(text, word))
        replies = _replacement_reply(answer)["replacements"]
    assert lcl._splice_replacements(text, spans, replies) == spoken


def test_the_echo_of_a_kept_sentence_is_asked_again_through_the_pass():
    ledger = _ledger(SEA)
    slot = _Slot(repairs={SEA: [_replacement_reply("The sea remembers."), _replacement_reply("speaks")]})
    receipt = lcl.run_ledger_clean(ledger, slot_fn=slot, bank_id="original")
    assert ledger["lines"][1]["text"] == "The sea remembers. And sometimes, it speaks what the light cannot reach."
    attempt = receipt["rows"][0]["attempts"][0]
    assert [bool(call["error"]) for call in attempt["calls"]] == [True, False]



@pytest.mark.parametrize("text, quote, spoken", [
    ("\u4eca\u665a\u7684\u90a3\u4e2a\u7535\u8bdd\u4ead\u91cc\uff0c\u90a3\u58f0\u505c\u4e0b\u6765\u7684\u8349\u6599\u58f0\uff0c\u5012\u662f\u66f4\u96be\u5fd8\u3002",
     "\u90a3\u58f0\u505c\u4e0b\u6765\u7684\u8349\u6599\u58f0",
     "\u4eca\u665a\u7684\u90a3\u4e2a\u7535\u8bdd\u4ead\u91cc\uff0c\u5012\u662f\u66f4\u96be\u5fd8\u3002"),
    ("Well, (sighs), I never.", "(sighs)", "Well, I never."),
    ("Then (a pause). Gone.", "(a pause)", "Then. Gone."),
    ("(sighs), I never.", "(sighs)", "I never."),
    ("Wait... (sighs) no?!", "(sighs)", "Wait...  no?!"),
])
def test_removing_a_span_leaves_one_mark_at_the_seam(text, quote, spoken):
    start = text.index(quote)
    spans = lcl._merge_repair_spans(text, [(start, start + len(quote))])
    got = lcl._splice_replacements(text, spans, _replacement_reply("")["replacements"])
    assert got == spoken



def test_two_different_end_marks_stay_together_at_a_seam():
    text = "Run! (beat) ? Why"
    start = text.index("(beat)")
    spans = lcl._merge_repair_spans(text, [(start, start + len("(beat)"))])
    got = lcl._splice_replacements(text, spans, _replacement_reply("")["replacements"])
    assert got == "Run!? Why"
