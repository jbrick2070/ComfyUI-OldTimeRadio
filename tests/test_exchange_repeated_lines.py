"""An exchange that says a spoken line again is asked once more (a live
Japanese episode played the same two lines twice, 2026-11-29)."""

from __future__ import annotations

from nodes import _otr_compose_exchange as CE

FIRST = "I need proof of that recording, right now."
SECOND = "You will get it when I show you what I hold."
NEXT = "Then show me before the tide comes in."


def test_a_line_already_spoken_is_named():
    prior = ["d002|KENJI: " + FIRST, "d003|SUNAN: " + SECOND]
    reasons = CE.repeated_lines({"d004": FIRST, "d005": NEXT}, prior)
    assert len(reasons) == 1 and reasons[0].startswith("d004 repeats")


def test_one_line_said_twice_in_the_same_exchange_is_named():
    assert CE.repeated_lines({"d002": FIRST, "d003": FIRST}, [])


def test_new_lines_and_short_replies_pass():
    prior = ["d002|KENJI: No!"]
    assert CE.repeated_lines({"d004": "No!", "d005": NEXT}, prior) == []


def test_the_exchange_is_asked_again_and_the_new_lines_are_kept():
    replies = ["d004|KENJI: " + FIRST + "\nd005|SUNAN: " + SECOND,
               "d004|KENJI: " + NEXT + "\nd005|SUNAN: Not before I count to ten."]
    asks = []

    def generate(messages, **_kwargs):
        asks.append(messages)
        return replies[len(asks) - 1]

    class Passes:
        ok, reasons = True, []

    result = CE.compose_exchange(
        [CE.VoicedSlot("d004", "KENJI", "press"),
         CE.VoicedSlot("d005", "SUNAN", "resist")],
        {}, ["d002|KENJI: " + FIRST, "d003|SUNAN: " + SECOND], [],
        generate_fn=generate, tier_a_check=lambda *_: Passes(),
        system_prompt="Write the scene.")
    assert result.status == "ok_repaired" and len(asks) == 2
    assert result.lines["d004"] == NEXT
    assert any("repeats a line already spoken" in m["content"] for m in asks[1])


def test_a_hindi_line_that_changes_only_its_vowel_signs_is_new():
    prior = ["d002|MIRA: \u0924\u0941\u092e \u0935\u0939\u093e\u0901 \u091c\u093e\u0924\u0947 \u0925\u0947\u0964"]
    assert CE.repeated_lines(
        {"d004": "\u0924\u0941\u092e \u0935\u0939\u093e\u0901 \u091c\u093e\u0924\u0940 \u0925\u0940\u0964"}, prior) == []


class _Line:
    def __init__(self, text):
        self.text = text


def test_a_single_line_that_repeats_is_asked_for_again():
    heard = ["KENJI: " + FIRST]
    kept = CE.unrepeated(_Line(FIRST), heard, lambda: _Line(NEXT))
    assert kept.text == NEXT
    assert CE.unrepeated(_Line(NEXT), heard, lambda: 1 / 0).text == NEXT  # not asked


def test_the_first_line_stands_when_the_second_is_no_better():
    heard = ["KENJI: " + FIRST]
    first = _Line(FIRST)
    assert CE.unrepeated(first, heard, lambda: _Line(FIRST)) is first
    from nodes import _otr_line_composer as LC

    def _cannot():
        raise LC.LineCompositionFailedError(attempts=[], request=None)

    assert CE.unrepeated(first, heard, _cannot) is first


def test_a_provider_failure_on_the_second_ask_is_not_swallowed():
    import pytest

    class OpenRouterCallFailedError(RuntimeError):
        pass

    def _billing():
        raise OpenRouterCallFailedError("402 payment required")

    with pytest.raises(OpenRouterCallFailedError):
        CE.unrepeated(_Line(FIRST), ["KENJI: " + FIRST], _billing)


def test_an_exchange_is_judged_against_lines_older_than_its_prompt_window():
    result = CE.compose_exchange(
        [CE.VoicedSlot("d008", "KENJI", "press"),
         CE.VoicedSlot("d009", "SUNAN", "resist")],
        {}, ["d007|SUNAN: " + NEXT],
        [], generate_fn=lambda *_a, **_k: (
            "d008|KENJI: " + FIRST + "\nd009|SUNAN: A different answer entirely."),
        tier_a_check=lambda *_: type("Ok", (), {"ok": True, "reasons": []})(),
        system_prompt="Write the scene.",
        heard_lines=["d002|KENJI: " + FIRST, "d007|SUNAN: " + NEXT])
    assert result.status == "fail"


def test_the_writer_checks_its_single_lines():
    import inspect

    from nodes import OTR_LedgerScriptWriter as W

    source = inspect.getsource(W)
    assert "_OTRCX.unrepeated(" in source
    assert "_OTRCX.told_not_to_repeat(" in source


def test_the_second_ask_changes_the_prompt_not_the_temperature():
    from nodes import _otr_line_composer as LC

    request = LC.LineRequest(speaker="KENJI", intent="press", mood="tense",
                             canon_header="", last_lines=[],
                             continuity_slice="Keep the key.")
    again = CE.told_not_to_repeat(request, FIRST)
    assert again.continuity_slice.startswith("Keep the key.\n")
    assert FIRST in again.continuity_slice and request.continuity_slice == "Keep the key."


def test_everyday_replies_may_recur():
    heard = ["KENJI: What do you mean?", "SUNAN: I don't know."]
    assert CE.repeated_lines(
        {"d004": "What do you mean?", "d005": "I don't know."}, heard) == []
