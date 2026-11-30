"""Words in the wrong alphabet are found and rewritten (2026-11-29)."""

import json
from pathlib import Path

import pytest

from nodes import _otr_stray_script as STRAY

NODES = Path(__file__).resolve().parents[1] / "nodes"

# Both seen on live Hindi episodes: Cyrillic and Greek letters inside a name,
# and a cast name written wholly in Bengali.
MIXED = "\u0917\u0440\u0438\u0444\u093f\u0928"
BENGALI = "\u09b9\u09be\u09ae\u09bf\u09a6"
GRIFFIN = "\u0917\u093f\u092b\u093f\u0928"
HINDI_LINE = "\u092e\u0941\u091d\u0947, " + MIXED + ", \u091a\u0932\u094b\u0964"


def _led(iso_label, *texts):
    from nodes import _otr_episode_languages as EL
    meta = {}
    meta.update(EL.resolve_ledger(EL.row_by_iso(iso_label).label))
    return {"meta": meta, "cast": [{"name": "GRIFFIN VANCE"}],
            "lines": [{"line_id": "l%d" % i, "text": t, "compose_flags": [],
                       "speaker_role": "character"}
                      for i, t in enumerate(texts)]}


def _answers(*words):
    calls = []

    def slot(*args, **kwargs):
        calls.append(1)
        return json.dumps({"words": [{"n": i, "word": w}
                                     for i, w in enumerate(words, 1)]},
                          ensure_ascii=False)

    slot.calls = calls
    return slot


@pytest.mark.parametrize("text, iso, found", [
    (HINDI_LINE, "hi", [MIXED]),
    (BENGALI + " \u0906\u092f\u093e", "hi", [BENGALI]),
    ("NASA \u0915\u093e nights \u0938\u093f\u0917\u094d\u0928\u0932", "hi", []),
    ("\u03b2-\u0915\u093f\u0930\u0923 5 \u00b5m", "hi", []),
    ("\u5f7c\u306fRadio\u3092\u805e\u3044\u305f\u3002\u30e9\u30b8\u30aa\u30fc\u3005", "ja", []),
    ("\u5f7c\u306f\u0433\u0440\u0438\u3092\u898b\u305f\u3002", "ja", ["\u0433\u0440\u0438"]),
    ("\u4ed6\u770b\u89c1\uc548\ub155\u4e86\u3002", "zh", ["\uc548\ub155"]),
    (MIXED, "en", []),
    (MIXED, "es", []),
    ("\u4ed6\u5728\u6d4b\u8bd5\u03b2\u7248\u3002", "zh", []),
    # Greek inside a Hindi name, and a whole name typed in Greek.
    ("\u0917\u094d\u0930\u093f\u03c6\u093f\u0928", "hi",
     ["\u0917\u094d\u0930\u093f\u03c6\u093f\u0928"]),
    ("\u0935\u0939 \u0393\u03c1\u03af\u03c6\u03b9\u03bd \u0939\u0948", "hi",
     ["\u0393\u03c1\u03af\u03c6\u03b9\u03bd"]),
    ("\u7535\u963b\u662f5k\u03a9\u5de6\u53f3\uff0c25\u00ba\u3002", "zh", []),
    ("\u03b1\u03b2\u7c92\u5b50\u30925\u00b5m\u6e2c\u308b\u3002", "ja", []),
])
def test_only_wrong_alphabet_words_are_found(text, iso, found):
    assert [text[a:b] for a, b in STRAY.stray_spans(text, iso)] == found


def test_the_word_is_rewritten_and_the_rest_is_untouched():
    led = _led("hi", HINDI_LINE, "\u0920\u0940\u0915 \u0939\u0948\u0964")
    slot = _answers(GRIFFIN)
    receipt = STRAY.repair(led, slot_fn=slot)
    assert led["lines"][0]["text"] == HINDI_LINE.replace(MIXED, GRIFFIN)
    assert led["lines"][0]["char_count"] == len(led["lines"][0]["text"])
    assert led["lines"][1]["text"] == "\u0920\u0940\u0915 \u0939\u0948\u0964"
    assert (receipt["fixed_words"], receipt["unfixed_words"]) == (1, 0)
    assert len(slot.calls) == 1


def test_a_rewrite_in_the_wrong_alphabet_is_refused_and_the_row_ships():
    led = _led("hi", HINDI_LINE)
    receipt = STRAY.repair(led, slot_fn=_answers("Griffin"))
    # The foreign letters inside the Hindi word come out; the row is flagged.
    assert led["lines"][0]["text"] == HINDI_LINE.replace(MIXED, "गन")
    assert STRAY.STRAY_SCRIPT_FLAG in led["lines"][0]["compose_flags"]
    assert receipt["rows"][0]["dropped"] == [MIXED]


def test_a_dead_model_never_stops_the_run():
    def slot(*args, **kwargs):
        raise RuntimeError("out of memory")

    led = _led("hi", HINDI_LINE)
    STRAY.repair(led, slot_fn=slot)
    assert led["lines"][0]["text"] == HINDI_LINE.replace(MIXED, "गन")


@pytest.mark.parametrize("iso", ["en", "es"])
def test_latin_script_episodes_make_no_call(iso):
    led = _led(iso, MIXED)
    before = json.dumps(led, sort_keys=True)
    slot = _answers(GRIFFIN)
    assert STRAY.repair(led, slot_fn=slot) == {}
    assert not slot.calls and json.dumps(led, sort_keys=True) == before


def test_the_source_text_rows_are_left_alone():
    led = _led("hi", HINDI_LINE)
    led["lines"][0]["compose_flags"] = ["verbatim_source"]
    slot = _answers(GRIFFIN)
    STRAY.repair(led, slot_fn=slot)
    assert not slot.calls and led["lines"][0]["text"] == HINDI_LINE


def test_the_writer_runs_it_inside_the_clean_window():
    source = (NODES / "_otr_writer_tail.py").read_text(encoding="utf-8")
    cleanup = source.index("_OTRLCLEAN.run_ledger_cleanup(")
    stray = source.index("_OTRSTRAY.repair(")
    reconcile = source.index("_clean_window.reconcile()")
    assert cleanup < stray < reconcile


TWO = MIXED + " \u0914\u0930 " + BENGALI + " \u0906\u090f\u0964"


@pytest.mark.parametrize("reply", [
    # Numbered from zero: every rewrite would land one word early.
    [(0, GRIFFIN), (1, "\u0939\u093e\u092e\u093f\u0926")],
    # A different word, not a respelling of the one typed.
    [(1, "\u0916\u093f\u0921\u093c\u0915\u0940")],
    # The whole line in place of one word, and a sentence break.
    [(1, GRIFFIN + " \u0914\u0930 \u0939\u093e\u092e\u093f\u0926 \u0906\u090f")],
    [(2, "\u0939\u093e\u092e\u093f\u0926\u0964")],
])
def test_a_bad_reply_changes_nothing(reply):
    def slot(*args, **kwargs):
        return json.dumps({"words": [{"n": n, "word": w} for n, w in reply]},
                          ensure_ascii=False)

    led = _led("hi", TWO)
    STRAY.repair(led, slot_fn=slot)
    # No bad reply lands. The garbled Hindi word loses its foreign letters;
    # the whole Bengali word stays as written.
    assert led["lines"][0]["text"] == TWO.replace(MIXED, "\u0917\u0928")


def test_the_asks_per_episode_are_bounded():
    led = _led("hi", *[HINDI_LINE] * 20)
    slot = _answers("Griffin")
    STRAY.repair(led, slot_fn=slot)
    # A refused reply is asked twice.
    assert len(slot.calls) == 2 * STRAY._MAX_ROWS_PER_EPISODE


def test_a_repeated_word_is_fixed_everywhere_with_one_ask():
    led = _led("hi", *[HINDI_LINE] * 10)
    slot = _answers(GRIFFIN)
    receipt = STRAY.repair(led, slot_fn=slot)
    assert len(slot.calls) == 1 and receipt["unfixed_words"] == 0
    assert {row["text"] for row in led["lines"]} == {
        HINDI_LINE.replace(MIXED, GRIFFIN)}


def test_a_dotted_letter_matches_either_spelling():
    assert STRAY._keeps_native_letters(
        "\u095b\u094b\u0443\u093e", "\u091c\u093c\u094b\u092f\u093e", "hi")


@pytest.mark.parametrize("text, iso, expected", [
    ("nights की कहानी", "hi", ["nights"]),
    ("今夜のsignalは静かだ", "ja", ["signal"]),
    # Names, titles, acronyms, units, addresses and codes stay.
    ("SIGNAL LOST और Romeo and Juliet", "hi", []),
    ("वह 5 km दूर iPhone mp3 लाया", "hi", []),
    ("他去了 example.com 和 FBI", "zh", []),
    ("the keeper nights", "es", []),
])
def test_only_an_untranslated_english_word_counts(text, iso, expected):
    assert [text[a:b] for a, b in STRAY.english_spans(text, iso)] == expected


ENGLISH_LINE = "nights की कहानी"
NIGHTS = "रातें"


def test_an_english_word_is_rewritten():
    led = _led("hi", ENGLISH_LINE)
    STRAY.repair(led, slot_fn=_answers(NIGHTS))
    assert led["lines"][0]["text"] == ENGLISH_LINE.replace("nights", NIGHTS)


def test_my_story_keeps_its_english():
    led = _led("hi", ENGLISH_LINE)
    led["meta"]["source_bank"] = "my_story"
    slot = _answers(NIGHTS)
    STRAY.repair(led, slot_fn=slot)
    assert led["lines"][0]["text"] == ENGLISH_LINE and not slot.calls


def test_a_whole_english_sentence_and_a_music_prompt_are_left_alone():
    led = _led("hi", ENGLISH_LINE + " leave those things alone",
               "tense jazz quartet " + ENGLISH_LINE, ENGLISH_LINE)
    led["lines"][2]["speaker_role"] = "music"
    before = [row["text"] for row in led["lines"]]
    slot = _answers(NIGHTS)
    STRAY.repair(led, slot_fn=slot)
    assert [row["text"] for row in led["lines"]] == before and not slot.calls


@pytest.mark.parametrize("text", [
    "गाड़ी 60 mph पर थी",
    "बस 5 min रुको",
    "इंजन का rpm देखो https://example.com अभी",
    "मुझे e-mail भेजो",
    "वह बोला go to the sea",
])
def test_units_addresses_and_sentences_are_left_alone(text):
    assert STRAY.english_spans(text, "hi") == []


def test_an_english_word_holding_a_foreign_letter_is_replaced_once():
    line = "रात nightsоक है"
    led = _led("hi", line)
    STRAY.repair(led, slot_fn=_answers(NIGHTS + "क"))
    assert led["lines"][0]["text"] == "रात " + NIGHTS + "क है"


def test_a_decomposed_accent_stays_with_its_word():
    assert STRAY.english_spans("\u0935\u0939 cafe\u0301 \u0917\u092f\u093e", "hi") == []


def test_wrong_alphabet_rows_are_asked_before_english_ones():
    led = _led("hi", *[ENGLISH_LINE.replace("nights", "word" + c) for c in "abcdefg"],
               HINDI_LINE)
    STRAY.repair(led, slot_fn=_answers(GRIFFIN))
    assert led["lines"][-1]["text"] == HINDI_LINE.replace(MIXED, GRIFFIN)


JAPANESE = "今宵、アリス・フランドرزと話す。"


def test_letters_the_model_cannot_respell_come_out_of_a_japanese_name():
    led = _led("ja", JAPANESE)
    slot = _answers("رز")
    receipt = STRAY.repair(led, slot_fn=slot)
    text = led["lines"][0]["text"]
    assert text == JAPANESE.replace("رز", "")
    assert not STRAY.stray_spans(text, "ja")
    assert receipt["rows"][0]["dropped"] == ["رز"]
    assert STRAY.STRAY_SCRIPT_FLAG in led["lines"][0]["compose_flags"]
    start = JAPANESE.index("ر")
    assert STRAY._host_word(JAPANESE, start, start + 2).startswith(
        "フランドرز")


def test_a_whole_word_in_another_alphabet_stays_as_written():
    line = "वह " + BENGALI + " है।"
    led = _led("hi", line)
    STRAY.repair(led, slot_fn=_answers(BENGALI))
    assert led["lines"][0]["text"] == line


def test_an_accented_name_keeps_its_small_joining_word():
    assert STRAY.english_spans("\u0935\u0939 Fran\u00e7ois and Ren\u00e9 \u0917\u092f\u093e", "hi") == []



@pytest.mark.parametrize("iso, line", [
    ("zh", "\u6211\u559c\u6b22\u30a2\u30cb\u30e1\u548c\u6f2b\u753b\u3002"),
    ("ja", "\u5f7c\u5973\u306f\ud55c\uad6d\uc5b4\u3092\u8a71\u3059\u3002"),
])
def test_a_whole_foreign_word_without_spaces_stays(iso, line):
    led = _led(iso, line)
    STRAY.repair(led, slot_fn=_answers("x"))
    assert led["lines"][0]["text"] == line
