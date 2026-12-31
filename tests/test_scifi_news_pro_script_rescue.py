"""A script with its rows in the wrong places is still a script.

FOUND LIVE 2026-12-31, on a Mac episode with the Qwen4 writer. Four attempts, no
episode:

  1. a complete play with one bad heading, ``SCENE 1 continues: ...``;
  2. the same play with ``SCENE 1`` twice;
  3. no play at all -- the writer argued with the repair request;
  4. the announcer in mid-scene and no closing MUSIC.

The rescue at the end of the ladder read only attempt 4 and refused it. Attempt 1
would have been a fine episode. An audit may improve a story, it may never fail one:
the rescue now reads every draft, and accepts rows that are all there but misplaced.
"""
from __future__ import annotations

import pytest

from nodes import _otr_scifi_news_pro as scifi_news_pro
from nodes._otr_scifi_news_pro_markup import (
    ANNOUNCER_NAME as WHO,
    NewsProParseDefect,
    parse_scifi_news_pro_markup as parse,
)

CAST = ["Ada", "Bo"]

PLAY = (
    "TITLE: The Test",
    "MUSIC: theme up",
    f"{WHO}: Tonight, a test.",
    "SCENE 1: a room",
    "Ada: We begin the work.",
    "Bo: And we end it.",
    f"{WHO}: That was a test.",
    "CODA: The end.",
    "MUSIC: theme down",
    "END.",
)


def play(*edits):
    """The legal play with (row to find, rows to put in its place) applied."""
    rows = list(PLAY)
    for old, new in edits:
        at = rows.index(old)
        rows[at:at + 1] = [new] if isinstance(new, str) else list(new)
    return "\n".join(rows)


def spoken(script):
    return [(line.speaker, line.text) for scene in script.scenes for line in scene.lines]


def rescue(text):
    honest, defects = parse(text, CAST)
    assert honest is None and defects, "the honest path must still refuse this"
    script, refused = parse(text, CAST, salvage=True)
    assert script is not None, [str(d) for d in refused]
    return script


# --- the parser: rows that are there but out of place ------------------------
def test_a_second_opening_cue_is_no_defect_at_all():
    """Ordinary radio, and 11 of the 22 first drafts Qwen4 had refused on
    2026-12-31. The ledger has one opening cue, so the other is not played."""
    text = play((f"{WHO}: Tonight, a test.", (f"{WHO}: Tonight, a test.", "MUSIC: a stab")))
    script, defects = parse(text, CAST)
    assert not defects
    assert script.music_open == "theme up"
    assert any("a stab" in row for row in script.normalizations)


@pytest.mark.parametrize("heading", [
    "SCENE 1 continues: the same room",
    "SCENE 1 CONTINUES - later, the yard: rain",
])
def test_a_worded_scene_heading_opens_the_next_scene(heading):
    text = play(("Bo: And we end it.", (heading, "Bo: And we end it.")))
    _none, defects = parse(text, CAST)
    assert [d.code for d in defects] == [NewsProParseDefect.BAD_LINE_SHAPE]
    assert "SCENE 2: <setting>" in defects[0].detail
    script = rescue(text)
    assert [scene.n for scene in script.scenes] == [1, 2]
    assert spoken(script) == [("Ada", "We begin the work."), ("Bo", "And we end it.")]
    assert not script.adopted_speakers


def test_a_repeated_scene_number_is_renumbered():
    script = rescue(play(
        ("Bo: And we end it.", ("SCENE 1: the yard", "Bo: And we end it."))))
    assert [(s.n, s.setting) for s in script.scenes] == [(1, "a room"), (2, "the yard")]
    assert any("numbered 2" in row for row in script.speaker_resolutions)


def test_a_missing_closing_cue_brings_the_theme_back():
    script = rescue(play(("MUSIC: theme down", ())))
    assert script.music_close == script.music_open == "theme up"


def test_a_cue_after_the_last_line_is_the_closing_one():
    script = rescue(play(
        ("Bo: And we end it.", ("Bo: And we end it.", "MUSIC: strings, slow")),
        ("MUSIC: theme down", ())))
    assert script.music_close == "strings, slow"
    assert not script.music_inter


def test_a_cue_between_two_lines_is_not_taken_for_the_closing_one():
    script = rescue(play(
        ("Bo: And we end it.", ("MUSIC: a sting", "Bo: And we end it.")),
        ("MUSIC: theme down", ())))
    assert script.music_close == "theme up"
    assert [cue for _n, cue in script.music_inter] == ["a sting"]


def test_an_introduction_below_the_first_heading_is_the_introduction():
    script = rescue(play(
        (f"{WHO}: Tonight, a test.", ()),
        ("SCENE 1: a room", ("SCENE 1: a room", f"{WHO}: Tonight, a test."))))
    assert script.announcer_intro == ("Tonight, a test.",)
    assert script.announcer_outro == ("That was a test.",)


def test_a_line_spoken_after_the_outro_stays_in_the_last_scene():
    script = rescue(play(
        ("Bo: And we end it.", ()),
        ("CODA: The end.", ("CODA: The end.", "Bo: And we end it."))))
    assert spoken(script)[-1] == ("Bo", "And we end it.")


def test_an_outro_below_the_coda_is_the_outro():
    script = rescue(play(
        (f"{WHO}: That was a test.", ()),
        ("CODA: The end.", ("CODA: The end.", f"{WHO}: That was a test."))))
    assert script.announcer_outro == ("That was a test.",)
    assert script.coda == "The end."


def test_a_heading_nobody_speaks_under_is_not_a_scene():
    script = rescue(play(
        ("SCENE 1: a room", ("SCENE 1: a street", "SCENE 2: a room"))))
    assert [(s.n, s.setting) for s in script.scenes] == [(1, "a room")]
    assert any("a street" in row for row in script.dropped_rows)


def test_rows_that_come_twice_and_text_after_the_end():
    script = rescue(play(
        ("SCENE 1: a room", ("TITLE: Another", "SCENE 1: a room")),
        ("CODA: The end.", ("CODA: So it goes.", "CODA: The end.")),
        ("END.", ("END.", "I hope you like it!"))))
    assert script.title == "The Test"
    assert script.coda == "The end."
    assert script.announcer_outro[-1] == "So it goes."
    assert any("I hope you like it" in row for row in script.dropped_rows)


def test_only_the_word_END_may_be_missing():
    assert rescue(play(("END.", ()))).coda == "The end."


@pytest.mark.parametrize("gone", [
    "TITLE: The Test",
    f"{WHO}: Tonight, a test.",
    f"{WHO}: That was a test.",
    "CODA: The end.",
])
def test_the_rescue_never_writes_a_missing_spoken_part(gone):
    script, defects = parse(play((gone, ())), CAST, salvage=True)
    assert script is None and defects


def test_the_rescue_needs_a_cue_to_borrow():
    script, defects = parse(
        play(("MUSIC: theme up", ()), ("MUSIC: theme down", ())), CAST, salvage=True)
    assert script is None and defects


def test_the_rescue_needs_somebody_to_speak():
    script, defects = parse(
        play(("Ada: We begin the work.", ()), ("Bo: And we end it.", ())),
        CAST, salvage=True)
    assert script is None and defects


# --- the ladder --------------------------------------------------------------
ARGUMENT = "I need to understand what you're asking me to do here."
BAD_HEADING = play(("Bo: And we end it.", ("SCENE 1 continues: a room", "Bo: And we end it.")))
TWICE = play(("Bo: And we end it.", ("SCENE 1: a room", "Bo: And we end it.")))
TWO_ROWS_LOST = play(
    ("Ada: We begin the work.", ("A door slams.", "Ada: We begin the work.", "Rain falls.")))


class ScriptedWriter:
    def __init__(self, *replies):
        self.replies, self.requests, self.temps = list(replies), [], []

    def __call__(self, messages, *, temperature, max_new_tokens):
        self.requests.append([(row["role"], row["content"]) for row in messages])
        self.temps.append(temperature)
        return self.replies.pop(0)


def ladder(writer):
    return scifi_news_pro._run_markup_ladder(
        writer, pass_id="script", system="system prompt", base_user="the assignment",
        envelope=None, cast_names=CAST, initial_temperature=0.75)


def test_the_draft_that_loses_the_least_is_the_one_delivered():
    raw, script, told = ladder(ScriptedWriter(
        BAD_HEADING, TWO_ROWS_LOST, ARGUMENT, TWO_ROWS_LOST))
    assert raw == BAD_HEADING and len(script.scenes) == 2
    assert told["salvaged"] and told["attempts"] == 4
    assert [row.selected for row in told["attempt_trace"]] == [True, False, False, False]
    assert told["attempt_trace"][0].parse_defects, "the receipt keeps what was wrong"


def test_of_equals_the_latest_is_delivered():
    raw, _script, told = ladder(ScriptedWriter(BAD_HEADING, TWICE, ARGUMENT, ARGUMENT))
    assert raw == TWICE
    assert [row.selected for row in told["attempt_trace"]] == [False, True, False, False]


def test_an_argument_is_not_a_draft():
    """There is nothing in it to repair, so the next request is the first one again,
    and not colder than the last."""
    writer = ScriptedWriter(BAD_HEADING, ARGUMENT, play())
    raw, _script, told = ladder(writer)
    assert raw == play() and not told.get("salvaged")
    assert writer.requests[2] == writer.requests[0]
    assert writer.temps[2] == writer.temps[1]
    assert told["cold_regenerations"] == 1


def test_four_arguments_still_fail_and_say_so():
    with pytest.raises(scifi_news_pro.NewsProScriptError) as caught:
        ladder(ScriptedWriter(*[ARGUMENT] * 4))
    assert "TITLE" in str(caught.value)


def test_a_silent_cast_member_is_asked_for_by_name():
    """"Keep everything that is valid" got the same script back word for word."""
    silent = play(("Bo: And we end it.", "Ada: And we end it."))
    writer = ScriptedWriter(silent, play())
    ladder(writer)
    request = writer.requests[1][-1][1]
    assert "Bo never speaks" in request and "two spoken rows" in request


def test_a_member_silent_only_because_their_rows_fell_outside_is_not_asked_for():
    lost = play(("Bo: And we end it.", ()), ("CODA: The end.", ("CODA: The end.", "Bo: And we end it.")))
    writer = ScriptedWriter(lost, play())
    ladder(writer)
    assert "never speaks" not in writer.requests[1][-1][1]


# --- what a review of the first version broke (2026-12-31) -------------------
def test_what_the_writer_says_about_its_script_is_not_spoken():
    script = rescue(play(
        ("END.", ("Note: I kept every legal row.", "Word count: 45", "END."))))
    assert spoken(script) == [("Ada", "We begin the work."), ("Bo", "And we end it.")]
    assert not script.adopted_speakers
    assert sum("outside the show" in row for row in script.dropped_rows) == 2


def test_a_new_character_inside_a_scene_is_still_adopted():
    script = rescue(play(
        ("Bo: And we end it.", ("Clerk: Sign here.", "Bo: And we end it."))))
    assert script.adopted_speakers == ("Clerk",)


def test_half_a_sentence_is_never_spoken():
    cut = "\n".join(PLAY[:7]) + "\nCODA: And so the last thing that the"
    script, defects = parse(cut, CAST, salvage=True)
    assert script is None and any("CODA" in str(d) for d in defects)


def test_a_closing_cue_needs_no_full_stop():
    script = rescue(play(("END.", ())))
    assert script.music_close == "theme down" and not script.dropped_rows


@pytest.mark.parametrize("last", ["\u0645\u0627\u0630\u0627 \u061f", "\u0e08\u0e1a\u0e41\u0e25\u0e49\u0e27"])
def test_a_coda_in_arabic_or_thai_is_not_taken_for_half_a_sentence(last):
    text = "\n".join((*PLAY[:6], "MUSIC: theme down", PLAY[6], f"CODA: {last}"))
    assert rescue(text).coda == last


def test_a_script_written_twice_is_played_once():
    script = rescue("\n".join(PLAY[:-1] + PLAY))
    assert len(script.scenes) == 1 and script.announcer_outro == ("That was a test.",)


def test_a_script_begun_again_uses_the_whole_copy():
    script = rescue("\n".join(PLAY[:5] + PLAY))
    assert spoken(script) == [("Ada", "We begin the work."), ("Bo", "And we end it.")]
    assert script.coda == "The end."


def test_a_first_copy_that_broke_off_is_not_the_one_played():
    script = rescue("\n".join(PLAY[:7] + ("CODA: And so the last thing that the",) + PLAY))
    assert script.coda == "The end."


def test_a_short_first_copy_does_not_beat_the_rewrite():
    short = (*PLAY[:5], *PLAY[6:9], "Let me redo that with both characters.")
    assert ("Bo", "And we end it.") in spoken(rescue("\n".join(short + PLAY)))


def test_two_copies_with_worded_headings_are_played_once():
    once = play(("SCENE 1: a room", "SCENE 1 - a room: night"), ("END.", ()))
    script = rescue("\n".join((once, once, "END.")))
    assert len(script.scenes) == 1 and script.announcer_outro == ("That was a test.",)


def test_a_script_begun_a_thousand_times_is_refused_not_a_crash():
    script, _defects = parse("\n".join(PLAY[:4] * 1500), CAST, salvage=True)
    assert script is None


@pytest.mark.parametrize("heading", [
    "SCENE 2 (Bo): the lab", "SCENE 2, Ada: a quiet lab", "SCENE 2 - Ada: later that night"])
def test_a_heading_that_names_somebody_is_not_spoken(heading):
    script = rescue(play(("Bo: And we end it.", (heading, "Bo: And we end it."))))
    assert [scene.n for scene in script.scenes] == [1, 2]
    assert spoken(script) == [("Ada", "We begin the work."), ("Bo", "And we end it.")]


def test_a_coda_in_mid_play_does_not_end_it():
    script = rescue(play(("Bo: And we end it.", (
        "CODA: So far.", "MUSIC: a bridge", "SCENE 2: the yard", "MUSIC: a sting",
        "Bo: And we end it."))))
    assert script.music_close == "theme down"
    assert [cue for _n, cue in script.music_inter] == ["a bridge", "a sting"]
    assert [scene.n for scene in script.scenes] == [1, 2]
    assert script.coda == "The end."


def test_a_line_behind_a_scene_number_is_spoken():
    text = play(("Bo: And we end it.", "SCENE 1 - Bo: And we end it."))
    script = rescue(text)
    assert spoken(script)[-1] == ("Bo", "And we end it.")
    assert len(script.scenes) == 1 and not script.adopted_speakers


def test_a_stub_is_not_chosen_over_a_whole_play():
    whole = play(("Bo: And we end it.", (
        "(a beat)", "Bo: One more reading, and then we go home for good.")))
    stub = play(("Ada: We begin the work.", "Ada: Yes."), ("Bo: And we end it.", "Bo: No."),
                ("MUSIC: theme down", ()))
    raw, _script, _told = ladder(ScriptedWriter(whole, stub, stub, stub))
    assert raw == whole


def test_a_draft_that_lost_a_scene_is_not_chosen_over_one_that_lost_a_row():
    one_scene = play(("MUSIC: theme down", ()))
    both = play(("Bo: And we end it.", (
        "(a pause)", "Bo: And we end it.", "SCENE 2: the yard", "Ada: The rain has come.")))
    raw, script, _told = ladder(ScriptedWriter(one_scene, one_scene, one_scene, both))
    assert raw == both and len(script.scenes) == 2


def test_a_writer_stuck_in_a_loop_is_not_chosen_over_a_whole_play():
    whole = play(("Bo: And we end it.", ("(a beat)", "Bo: And we end it.")))
    loop = play(("Ada: We begin the work.", ("Ada: Again, again, again.",) * 30
                 + ("(a beat)", "(a beat)", "(a beat)")))
    raw, _script, _told = ladder(ScriptedWriter(loop, whole, whole, whole))
    assert raw == whole


def test_a_title_in_underscores_is_still_a_script():
    marked = play(("TITLE: The Test", "__TITLE: The Test__"),
                  ("SCENE 1: a room", "__SCENE 1: a room__"), ("MUSIC: theme down", ()))
    raw, _script, told = ladder(ScriptedWriter(*[marked] * 4))
    assert raw == marked and told["salvaged"]


@pytest.mark.parametrize("written, printed", [
    ("DR. ELARA VASquez", "DR. ELARA VASQUEZ"),
    ("Elara VASquez", "Elara Vasquez"),
    ("VASquez", "Vasquez"),
    ("Ronald McDonald", "Ronald McDonald"),
    ("Dr. Li DiMarco", "Dr. Li DiMarco"),
    ("MAREN OLSTADT", "MAREN OLSTADT"),
    ("HAL 9000", "HAL 9000"),
])
def test_a_cast_name_is_printed_in_one_case(written, printed):
    shape = scifi_news_pro.CastShape(
        name=written, role="r", want="w", pressure="p", register="plain")
    assert shape.name == printed
