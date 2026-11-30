"""Speech text keeps the episode's language: a Spanish line said "1947" in
English, and "$50" became "dollars50" everywhere (review, 2026-11-29)."""

from __future__ import annotations

import pytest

from nodes import _otr_episode_languages as EL
from nodes import _otr_readiness as R


def _led(iso, text):
    return {"meta": EL.resolve_ledger(EL.row_by_iso(iso).label),
            "lines": [{"line_id": "b1", "speaker_role": "character",
                       "text": text}]}


def test_english_spells_a_dollar_amount_the_way_it_is_said():
    out, receipt = R.normalize_for_delivery("Dr. Gomez paid $50 for 50% of it.")
    assert out == "Doctor Gomez paid fifty dollars for fifty percent of it."
    assert receipt["numbers_expanded"] == 2


@pytest.mark.parametrize("iso, text, said", [
    ("es", "En 1947, el Dr. G\u00f3mez pag\u00f3 el 50%.",
     "En mil novecientos cuarenta y siete, el Dr. G\u00f3mez pag\u00f3 el cincuenta por ciento."),
    ("fr", "En 1947, 50%.", "En mille neuf cent quarante-sept, cinquante pour cent."),
])
def test_a_latin_language_speaks_its_own_numbers(iso, text, said):
    led = _led(iso, text)
    R.phase_7_audio_readiness(led)
    assert led["lines"][0]["text_for_tts"] == said


@pytest.mark.parametrize("iso, text", [
    ("ja", "\u5f7c\u306f1947\u5e74\u306b50%\u3092\u6255\u3063\u305f\u3002"),
    ("zh", "\u4ed6\u57281947\u5e74\u4ed8\u4e8650%\u3002"),
    ("hi", "\u0909\u0938\u0928\u0947 1947 \u092e\u0947\u0902 50% \u0926\u093f\u090f\u0964"),
])
def test_other_languages_leave_their_digits_to_the_voice(iso, text):
    led = _led(iso, text)
    R.stamp_text_for_tts_delivery(led)
    assert led["lines"][0]["text_for_tts"] == text



@pytest.mark.parametrize("text", ["1.947", "3,5", "1 234", "10:30", "3\u00b0"])
def test_a_number_with_a_separator_is_left_to_the_voice(text):
    out, _receipt = R.normalize_for_delivery("Son " + text + ".", "es")
    assert out == "Son " + text + "."


def test_a_dollar_sign_after_letters_is_not_moved():
    out, _receipt = R.normalize_for_delivery("It cost US$5.")
    assert "dollars5" not in out and "US5" not in out



@pytest.mark.parametrize("text, said", [
    ("It cost $5 million.", "It cost five million dollars."),
    ("It was $5, not $50.", "It was five dollars, not fifty dollars."),
    ("Only $3.50 today.", "Only three dollars and fifty cents today."),
    ("It cost $1,500.", "It cost one thousand, five hundred dollars."),
])
def test_english_dollar_amounts_read_as_spoken(text, said):
    assert R.normalize_for_delivery(text)[0] == said



@pytest.mark.parametrize("text", ["Una pel\u00edcula en 3D.", "Un archivo MP3.", "El vuelo 2B."])
def test_a_number_glued_to_letters_is_left_alone(text):
    assert R.normalize_for_delivery(text, "es")[0] == text


def test_one_decimal_dollar_amount():
    assert R.normalize_for_delivery("Only $3.5 left.")[0] == "Only three dollars and fifty cents left."
