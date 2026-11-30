"""A character who never spoke gets their line inside the story, never after
the sign-off (a live English episode, 2026-11-29)."""

from __future__ import annotations

from nodes import _otr_cast_coverage_repair as CCR
from nodes import _otr_line_composer as LC


def _row(beat_id, role, char_id, text):
    return {"line_id": beat_id, "beat_id": beat_id, "speaker_role": role,
            "char_id": char_id, "speaker": char_id.upper(), "text": text,
            "skip": False, "compose_flags": []}


def _ledger():
    rows = [_row("m001", "music_open", "music_open", ""),
            _row("b001", "announcer", "announcer", "Good evening."),
            _row("b002", "character", "c02", "Who is there?"),
            _row("b003", "character", "c03", "Only the wind."),
            _row("b004", "announcer", "announcer", "And so it ended."),
            _row("m002", "music_close", "music_close", "")]
    return {"meta": {}, "lines": rows,
            "beats": [{"beat_id": r["beat_id"], "line_ids": [r["line_id"]],
                       "scene_id": "s1"} for r in rows],
            "cast": [{"char_id": c, "name": c.upper()}
                     for c in ("announcer", "c02", "c03", "c04")]}


def _repair(monkeypatch, compose):
    monkeypatch.setattr(CCR._OTRLC, "compose_line", compose)
    monkeypatch.setattr(CCR._OTRLF, "cast_coverage_gaps",
                        lambda data: [("c04", "C04")])
    led = _ledger()
    receipt = CCR.repair_zero_coverage_cast(
        led, creative_fn=None, canon_header="", style_descriptor="",
        source_bank_id="original", meta={})
    return led, receipt


def test_the_new_line_goes_before_the_last_exchange_and_never_after_the_close(monkeypatch):
    asked = []

    def compose(*, req, **_kwargs):
        asked.append(req)
        return LC.LineResult("I heard it too.", ())

    led, receipt = _repair(monkeypatch, compose)
    assert receipt["repaired"] == ["c04"]
    order = [r["beat_id"] for r in led["lines"]]
    assert order == ["m001", "b001", "b002", "b005", "b003", "b004", "m002"]
    assert [b["beat_id"] for b in led["beats"]] == order
    assert led["beats"][3]["scene_id"] == "s1"
    assert all("ended" not in text for _speaker, text in asked[0].last_lines)


def test_a_failed_ask_leaves_no_empty_row(monkeypatch):
    def compose(**_kwargs):
        raise LC.LineCompositionFailedError(attempts=[], request=None)

    led, receipt = _repair(monkeypatch, compose)
    assert receipt["failed"] == ["c04"] and len(led["lines"]) == 6


def test_a_stage_direction_alone_is_not_a_line(monkeypatch):
    led, receipt = _repair(
        monkeypatch, lambda **_kwargs: LC.LineResult("(sighs heavily)", ()))
    assert receipt["failed"] == ["c04"] and len(led["lines"]) == 6
