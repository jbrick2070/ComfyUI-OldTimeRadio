"""A caption must not end on a word or two left over on a cue of their own
(seen in the 2026-11-29 Spanish and Hindi episodes)."""

from __future__ import annotations

import pytest

from nodes import _otr_captions as CAP

CASES = [
    ("word_split", "palabra " * 10 + "cosas."),
    ("unicode_grapheme", "रात " * 30 + "हैं।"),
    ("cjk_chars", "他" * (CAP.MAX_CHARS_PER_LINE * 2) + "好。"),
]


@pytest.mark.parametrize("policy, text", CASES)
def test_the_last_cue_is_not_a_leftover(policy, text):
    plain = CAP.wrap_text(text, CAP.MAX_CHARS_PER_LINE, policy)
    assert CAP._ends_stranded(plain, CAP.MAX_CHARS_PER_LINE, 2, policy)
    cues = CAP.chunk_into_cues(text, wrap_policy=policy)
    lines = [line for cue in cues for line in cue.split("\\N")]
    assert len(lines) == len(plain)
    assert all(len(CAP._grapheme_clusters(line)) <= CAP.MAX_CHARS_PER_LINE
               for line in lines)
    assert not CAP._ends_stranded(lines, CAP.MAX_CHARS_PER_LINE, 2, policy)
    joiner = "" if policy == "cjk_chars" else " "
    assert joiner.join(lines) == text.strip()


def test_a_caption_that_ends_well_is_wrapped_as_before():
    text = ("ANNOUNCER: Tonight the keeper of the north light writes the last "
            "page of a log nobody was ever meant to read aloud to anyone.")
    plain = CAP.wrap_text(text)
    assert not CAP._ends_stranded(plain, CAP.MAX_CHARS_PER_LINE, 2, "word_split")
    assert [ln for cue in CAP.chunk_into_cues(text)
            for ln in cue.split("\\N")] == plain


def test_a_latin_run_inside_chinese_stays_whole():
    address = "www.signallostradioarchive.org/ep"
    text = "\u4ed6" * 30 + address + "\u4ed6" * 12
    cues = CAP.chunk_into_cues(text, wrap_policy="cjk_chars")
    assert any(address in line for cue in cues for line in cue.split("\\N"))
