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
