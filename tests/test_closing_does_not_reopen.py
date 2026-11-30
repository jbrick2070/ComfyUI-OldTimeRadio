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
    if iso != "en":
        instruction = EL.writer_language_instruction(EL.row_by_iso(iso))
        assert asks[0][-1]["content"].endswith(instruction)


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


CHARACTER_LINE = "その箱を開ける前に、私がこの鍵を渡さなければ、何も始まらない。"


@pytest.mark.parametrize("iso, closing, final_line, told", [
    # The three live closings, 2026-11-29.
    ("ja", "今宵もシグナル・ロストがお届けしました。" + CHARACTER_LINE,
     CHARACTER_LINE, "a character just said"),
    ("hi", "ठीक है, तो यह रहा वह अंतिम उद्घोषक का कथन:", "", "stopped at the colon"),
    ("ja", OPENINGS["ja"], "", "opens the show again"),
])
def test_each_bad_closing_is_named_to_the_model(iso, closing, final_line, told):
    assert told in LC.closing_defect(closing, OPENINGS["ja"], final_line, _meta(iso))


def test_a_closing_may_recall_a_few_words_of_the_story():
    assert not LC.closing_defect(
        "He said it was done, and the tin box has stayed shut from that night to this one.",
        "", "It is done.", _meta("en"))


@pytest.mark.parametrize("iso, expected", [
    ("zh", "以上是失落的信号。晚安。"),
    ("ja", "シグナル・ロスト でした。おやすみなさい。"),
    ("hi", "यह रहा सिग्नल लॉस्ट। शुभ रात्रि।"),
    ("en", "This has been SIGNAL LOST. Good night."),
])
def test_the_station_sign_off_is_punctuated_for_its_script(iso, expected):
    assert LC.fallback_announcer_outro("", episode_meta=_meta(iso)) == expected


def test_a_closing_cut_from_a_character_line_is_refused():
    assert "a character just said" in LC.closing_defect(
        "I will never go back.", "",
        "I will never go back. Not for you.", _meta("en"))


@pytest.mark.parametrize("iso, frame_line, intro, rest", [
    ("ja", "今夜、一場面：マクベス。", "今夜は別の話です。霧が深い夜でした。", "霧が深い夜でした。"),
    ("zh", "今晚，一场戏：マクベス。", "今晚是另一个故事。雾很大。", "雾很大。"),
])
def test_the_work_sentence_replaces_only_the_first_sentence(
        iso, frame_line, intro, rest):
    spliced = LC.splice_work_frame(intro, "マクベス", episode_meta=_meta(iso))
    assert spliced == frame_line + rest


def test_a_setting_that_ends_its_sentence_gets_one_stop():
    class Brief:
        setting, time_of_day, work_title = "码头。", "", ""

    line = LC.fallback_safe_open(Brief(), episode_meta=_meta("zh"))
    assert line.endswith("码头。") and "。。" not in line


def test_a_closing_that_recites_the_whole_opening_first_is_refused():
    opening = "\u4eca\u591c\u7684\u5348\u591c\u65f6\u5206 \u5728\u90a3\u95f4\u660f\u6697\u7684\u5ba1\u5224\u5ba4\u91cc \u7a76\u7adf\u8fd9\u4ef6\u8863\u7269\u80fd\u63ed\u5f00\u600e\u6837\u7684\u771f\u76f8"
    closing = opening + " \u8fd9\u4ef6\u620f\u670d\u6700\u7ec8\u8fd8\u662f\u5e2e\u4eba\u628a\u90a3\u573a\u9634\u8c0b\u7ed9\u6405\u4e86\u4e2a\u5929\u7ffb\u5730\u8986\u3002"
    assert LC.closing_reopens_the_show(closing, opening, _meta("zh"))


def test_a_short_farewell_is_not_a_quotation():
    assert not LC.closing_defect("Goodnight.", "", "Goodnight, Tom.", _meta("en"))


def test_a_note_without_a_stop_does_not_run_into_the_farewell():
    line = LC.fallback_announcer_outro(
        "\u539f\u8457\u662f\u5a01\u5c14\u65af\u7684\u5c0f\u8bf4", episode_meta=_meta("zh"))
    assert "\u5c0f\u8bf4\u3002\u665a\u5b89" in line


def test_a_stop_inside_a_quotation_does_not_split_the_opening():
    spliced = LC.splice_work_frame(
        "\u4eca\u591c\u306f\u300c\u5e30\u308d\u3046\u3002\u300d\u3067\u3059\u3002\u96e8\u3067\u3059\u3002",
        "\u30de\u30af\u30d9\u30b9", episode_meta=_meta("ja"))
    assert spliced == "\u4eca\u591c\u3001\u4e00\u5834\u9762\uff1a\u30de\u30af\u30d9\u30b9\u3002\u96e8\u3067\u3059\u3002"


@pytest.mark.parametrize("iso, opening, rest", [
    ("ja", "\u4eca\u591c\u306f\u5225\u306e\u8a71\uff01\uff1f\u96e8\u3067\u3059\u3002", "\u96e8\u3067\u3059\u3002"),
    ("hi", "\u0906\u091c \u0915\u0941\u091b \u0914\u0930 \u0939\u0948\u0964\u0964 \u092c\u093e\u0930\u093f\u0936 \u0939\u0948\u0964", "\u092c\u093e\u0930\u093f\u0936 \u0939\u0948\u0964"),
    ("en", "Tonight \u201cthe storm arrives. Rain falls.", "Rain falls."),
])
def test_the_second_sentence_survives_odd_punctuation(iso, opening, rest):
    spliced = LC.splice_work_frame(opening, "Macbeth", episode_meta=_meta(iso))
    sentence = LC.work_frame_sentence("Macbeth", episode_meta=_meta(iso))
    assert spliced.startswith(sentence) and spliced.endswith(rest)
    assert spliced[len(sentence):].strip() == rest


@pytest.mark.parametrize("closing, final_line", [
    ("Goodbye, friends.", "Goodbye."),
    ("\u665a\u5b89\uff0c\u670b\u53cb", "\u665a\u5b89\u3002"),
])
def test_a_farewell_that_starts_like_a_character_is_kept(closing, final_line):
    assert not LC.closing_defect(closing, "", final_line, _meta("en"))


def test_a_spanish_sign_off_reads_no_unproven_note():
    result = LC.compose_announcer_outro(
        creative_fn=lambda messages, **_kwargs: "",
        script_brief="A door stays locked", news_close_brief="",
        intro_text="", episode_meta=_meta("es"))
    assert "door" not in result.text


def test_a_work_title_that_asks_a_question_gets_no_extra_stop():
    assert LC.work_frame_sentence("Who's There?").endswith("There?")


def test_a_title_in_quotes_still_ends_the_sentence():
    assert LC.work_frame_sentence("The \u201cRaven\u201d").endswith("\u201d.")


def test_a_recited_short_chinese_line_is_refused():
    line = "\u6211\u6c38\u8fdc\u4e0d\u4f1a\u518d\u56de\u53bb\u4e86"
    assert LC.closing_defect(line + "\u3002\u665a\u5b89", "", line, _meta("zh"))


@pytest.mark.parametrize("iso, opening, rest", [
    ("en", "Tonight, we hear \u201cThe Purloined Letter.\u201d A cold fog rolls in.",
     "A cold fog rolls in."),
    ("ja", "\u4eca\u591c\u306f\u300c\u76d7\u307e\u308c\u305f\u624b\u7d19\u3002\u300d\u9727\u304c\u7acb\u3061\u8fbc\u3081\u308b\u3002",
     "\u9727\u304c\u7acb\u3061\u8fbc\u3081\u308b\u3002"),
])
def test_a_sentence_that_ends_inside_its_quote_keeps_the_next(iso, opening, rest):
    spliced = LC.splice_work_frame(opening, "Macbeth", episode_meta=_meta(iso))
    assert spliced.endswith(rest)



def test_a_quotation_and_its_speaker_are_one_sentence():
    spliced = LC.splice_work_frame('"Stop!" he said. Rain falls.', "Macbeth")
    assert spliced.endswith(". Rain falls.") and "he said" not in spliced



def test_a_farewell_that_grows_a_character_line_is_a_closing():
    assert not LC.closing_defect("Goodbye, friend, and good night.", "",
                                 "Goodbye, friend.", _meta("en"))
