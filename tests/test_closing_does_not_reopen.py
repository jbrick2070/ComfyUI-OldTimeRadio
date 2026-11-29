"""The closing announcer line must close the show: a live Japanese episode
repeated its opening word for word (2026-11-29)."""

from __future__ import annotations

import pytest

from nodes import _otr_episode_languages as EL
from nodes import _otr_line_composer as LC


def _meta(iso):
    return EL.resolve_ledger(EL.row_by_iso(iso).label)


OPENINGS = {
    "en": "Good evening. This is SIGNAL LOST, and the clock has stopped.",
    "ja": "こんばんは。今夜は鎖された扉の話です。",
    "zh": "晚上好。今晚的故事从一间密室开始。",
}
CLOSINGS = {
    "en": "The clock is running again, and nobody will say who wound it.",
    "ja": "扉は静かに閉じ、鍵は机の上に残りました。",
    "zh": "门终于关上了，钥匙留在桌上。",
}


@pytest.mark.parametrize("iso", sorted(OPENINGS))
def test_a_repeated_opening_is_not_a_closing(iso):
    meta = _meta(iso)
    assert LC.closing_reopens_the_show(OPENINGS[iso], OPENINGS[iso], meta)
    assert LC.closing_reopens_the_show(OPENINGS[iso], "", meta)
    assert not LC.closing_reopens_the_show(CLOSINGS[iso], OPENINGS[iso], meta)


def test_a_farewell_that_matches_the_greeting_is_a_closing():
    assert not LC.closing_reopens_the_show(
        "Buenas noches, y que el reloj descanse.", "", _meta("es"))


@pytest.mark.parametrize("iso", sorted(OPENINGS))
def test_the_model_is_told_and_asked_again(iso):
    asks = []

    def creative(messages, **_kwargs):
        asks.append(messages)
        return OPENINGS[iso] if len(asks) == 1 else CLOSINGS[iso]

    result = LC.compose_announcer_outro(
        creative_fn=creative, script_brief="A door is locked.",
        news_close_brief="", intro_text=OPENINGS[iso], episode_meta=_meta(iso))
    assert result.text == CLOSINGS[iso]
    assert "opens the show again" in asks[1][-1]["content"]


@pytest.mark.parametrize("iso", sorted(OPENINGS))
def test_a_model_that_only_reopens_gets_the_station_sign_off(iso):
    result = LC.compose_announcer_outro(
        creative_fn=lambda messages, **_kwargs: OPENINGS[iso],
        script_brief="A door is locked.", news_close_brief="",
        intro_text=OPENINGS[iso], episode_meta=_meta(iso))
    assert result.compose_flags == ("announcer_outro_structural_fallback",)
    assert not LC.closing_reopens_the_show(
        result.text, OPENINGS[iso], _meta(iso))
    if iso != "en":
        # An English note is never read out on another language's episode.
        assert "door" not in result.text


def test_signing_off_is_not_the_same_line_as_signing_on():
    assert not LC.closing_reopens_the_show(
        "This is SIGNAL LOST, signing off. Good night.",
        "This is SIGNAL LOST, signing on. Good evening.", _meta("en"))


def test_the_station_sign_off_still_reads_the_english_note():
    result = LC.compose_announcer_outro(
        creative_fn=lambda messages, **_kwargs: "",
        script_brief="A door stays locked", news_close_brief="",
        intro_text="", episode_meta=_meta("en"))
    assert "A door stays locked" in result.text
