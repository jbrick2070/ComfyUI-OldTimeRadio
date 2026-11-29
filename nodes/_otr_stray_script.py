"""Words written in the wrong alphabet.

A small writer model sometimes drops another script into a line: Cyrillic and
Greek letters inside a Hindi name, or a whole Hindi cast name in Bengali
letters (both seen on live episodes, 2026-11). The line still reads as text, so
nothing else notices, and the viewer sees it in captions and credits.

For the episode languages written in their own script (Hindi, Japanese,
Mandarin) Python finds those words, the model rewrites each one, and Python
puts back only a rewrite that is wholly in the episode's script. Latin letters
are always allowed: acronyms and English names are ordinary in all three.
English and the Latin-script languages make no call and change no byte. A word
the model cannot rewrite keeps its letters and the row is flagged; this pass
never stops a render. UTF-8, no BOM.
"""
from __future__ import annotations

import logging
import unicodedata
from typing import Any, Callable, MutableMapping

from pydantic import BaseModel, Field

try:
    from . import _otr_cast_display_names as _OTRCDN
    from . import _otr_episode_languages as _EPLANG
    from ._otr_ledger_clean import PROTECTED_ROW_FLAGS
    from ._otr_repair_prompts import make_dispatching_repair_factory
    from ._otr_structured_call import structured_call
    from ._otr_text_metrics import set_line_text_metrics
except ImportError:  # pragma: no cover -- flat test/standalone load
    import _otr_cast_display_names as _OTRCDN  # type: ignore
    import _otr_episode_languages as _EPLANG  # type: ignore
    from _otr_ledger_clean import PROTECTED_ROW_FLAGS  # type: ignore
    from _otr_repair_prompts import make_dispatching_repair_factory  # type: ignore
    from _otr_structured_call import structured_call  # type: ignore
    from _otr_text_metrics import set_line_text_metrics  # type: ignore

log = logging.getLogger("OTR")

RECEIPT_KEY = "stray_script"
RECEIPT_VERSION = "otr_stray_script_v1"

#: Stamped on a row that still holds a wrong-alphabet word after the ask.
STRAY_SCRIPT_FLAG = "stray_script_text"

#: Scripts every one of these episodes may carry beside its own.
_SHARED_LETTERS = ("LATIN", "FULLWIDTH LATIN", "MODIFIER LETTER")

#: Letters of the Japanese script block whose Unicode names start differently.
_EXTRA_LETTERS = {
    "ja": ("HALFWIDTH KATAKANA", "KATAKANA-HIRAGANA",
           "VERTICAL KANA REPEAT"),
}

#: Hindi puts a space between words, so the whole word is rewritten. Japanese
#: and Chinese do not, so only the foreign letters themselves are.
_SPACED = frozenset({"hi"})

_JOINERS = "‌‍"
_MAX_REPLACEMENT_CHARS = 40
_MAX_WORDS_PER_ROW = 8


class _Word(BaseModel):
    n: int
    word: str


class _Rewrites(BaseModel):
    words: list[_Word] = Field(min_length=1)


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _in_word(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LM" or ch in _JOINERS


def _is_foreign(ch: str, iso: str) -> bool:
    if not _is_letter(ch):
        return False
    allowed = (_OTRCDN._SCRIPTS[iso] + _EXTRA_LETTERS.get(iso, ())
               + _SHARED_LETTERS)
    return not unicodedata.name(ch, "").startswith(allowed)


def _words(text: str) -> "list[tuple[int, int]]":
    """Maximal runs of letters, their marks and joiners."""
    spans, start = [], None
    for index, ch in enumerate(text):
        if _in_word(ch):
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(text)))
    return spans


def stray_spans(text: str, iso: str) -> "list[tuple[int, int]]":
    """Where ``text`` carries letters of a script this episode does not use.

    One foreign letter standing alone, or beside Latin letters only, is a
    symbol (a Greek beta, a micro sign) and is left alone."""
    if iso not in _OTRCDN._SCRIPTS:
        return []
    found: "list[tuple[int, int]]" = []
    for start, end in _words(text):
        word = text[start:end]
        foreign = [i for i, ch in enumerate(word) if _is_foreign(ch, iso)]
        if not foreign:
            continue
        native = any(
            _is_letter(ch) and unicodedata.name(ch, "").startswith(
                _OTRCDN._SCRIPTS[iso]) for ch in word)
        if len(foreign) < 2 and not native:
            continue
        if iso in _SPACED:
            found.append((start, end))
            continue
        run_start = run_end = None
        for i, ch in enumerate(word):
            joins = (_is_foreign(ch, iso)
                     or (run_start is not None and not _is_letter(ch)))
            if joins:
                if run_start is None:
                    run_start = i
                run_end = i + 1
            elif run_start is not None:
                found.append((start + run_start, start + run_end))
                run_start = None
        if run_start is not None:
            found.append((start + run_start, start + run_end))
    return found


def _acceptable(replacement: str, iso: str) -> bool:
    """Wholly in the episode's script, and the size of a word."""
    if not replacement or len(replacement) > _MAX_REPLACEMENT_CHARS:
        return False
    allowed = _OTRCDN._SCRIPTS[iso] + _EXTRA_LETTERS.get(iso, ())
    marks = _OTRCDN._ALLOWED_MARKS.get(iso, set())
    if not any(_is_letter(ch) for ch in replacement):
        return False
    return all(ch == " " or ch in marks or ch in _JOINERS
               or unicodedata.name(ch, "").startswith(allowed)
               for ch in replacement)


def _ask(text: str, words: "list[str]", iso: str, *, meta: Any, names: "list[str]",
         slot_fn: Callable[..., str]) -> "dict[int, str]":
    hint = _OTRCDN._SCRIPT_HINT.get(iso, "")
    system = (
        "One line of a radio script has words typed in the wrong alphabet. "
        "Write each listed word again entirely in the episode's script, "
        "keeping its meaning; a personal or place name is transliterated. "
        "Return JSON only: {\"words\": [{\"n\": <the number the word is "
        "listed with>, \"word\": \"...\"}]}."
        + (" The script: " + hint if hint else "")
    )
    user = ("THE LINE: " + text + "\n"
            + ("CHARACTER NAMES IN THIS STORY: " + ", ".join(names) + "\n"
               if names else "")
            + "WORDS TO REWRITE:\n"
            + "\n".join(f"{i}. {word}" for i, word in enumerate(words, 1)))

    def _check(reply: _Rewrites) -> "str | None":
        if any(1 <= item.n <= len(words) and _acceptable(item.word.strip(), iso)
               for item in reply.words):
            return None
        return ("no word came back wholly in the episode's script; write "
                "each one with only that script's letters")

    # LLM slot: technical -- respelling a fixed word is extraction.
    result = structured_call(
        prompt=[{"role": "system", "content": _EPLANG.lead_system(
                    system, _EPLANG.native_translation_instruction(meta))},
                {"role": "user", "content": user}],
        schema=_Rewrites,
        slot_fn=slot_fn,
        base_temperature=0.2,
        structural_retry_temperature=0.1,
        repair_prompt_factory=make_dispatching_repair_factory(),
        post_validator=_check,
        max_new_tokens=128 + 48 * len(words),
        max_attempts=2,
        helper_name="stray_script",
    )
    accepted: "dict[int, str]" = {}
    for item in result.words:
        word = item.word.strip()
        if 1 <= item.n <= len(words) and _acceptable(word, iso):
            accepted.setdefault(item.n, word)
    return accepted


def repair(led_data: MutableMapping[str, Any], *,
           slot_fn: "Callable[..., str] | None") -> dict:
    """Rewrite wrong-alphabet words in the spoken rows. Returns the receipt it
    stamps on ``meta[RECEIPT_KEY]``; ``{}`` for a language this pass does not
    judge. Never raises."""
    meta = led_data.get("meta")
    if not isinstance(meta, MutableMapping):
        return {}
    try:
        iso = _EPLANG.row_from_meta(meta).iso
    except Exception:  # noqa: BLE001 -- an unreadable row judges nothing
        return {}
    if iso not in _OTRCDN._SCRIPTS:
        return {}
    names = [str(r.get("name") or "").strip()
             for r in (led_data.get("cast") or []) if isinstance(r, dict)]
    names = [n for n in names if n and n.upper() != "ANNOUNCER"]
    receipt: dict = {"receipt_version": RECEIPT_VERSION, "rows": [],
                     "fixed_words": 0, "unfixed_words": 0}
    for row in led_data.get("lines") or []:
        if not isinstance(row, MutableMapping):
            continue
        # The source's own words and Python's own facts are not the writer's.
        if PROTECTED_ROW_FLAGS & set(row.get("compose_flags") or ()):
            continue
        text = row.get("text")
        if not isinstance(text, str):
            continue
        spans = stray_spans(text, iso)[:_MAX_WORDS_PER_ROW]
        if not spans:
            continue
        words = [text[a:b] for a, b in spans]
        accepted: "dict[int, str]" = {}
        if slot_fn is not None:
            try:
                accepted = _ask(text, words, iso, meta=meta, names=names,
                                slot_fn=slot_fn)
            except Exception as exc:  # noqa: BLE001 -- the row ships flagged
                log.warning("[stray_script] the rewrite failed (%s)",
                            type(exc).__name__)
        fixed = text
        for number in range(len(spans), 0, -1):
            if number in accepted:
                start, end = spans[number - 1]
                fixed = fixed[:start] + accepted[number] + fixed[end:]
        if fixed != text:
            set_line_text_metrics(row, fixed)
        left = len(stray_spans(fixed, iso))
        if left:
            flags = list(row.get("compose_flags") or [])
            if STRAY_SCRIPT_FLAG not in flags:
                row["compose_flags"] = flags + [STRAY_SCRIPT_FLAG]
        receipt["fixed_words"] += len(accepted)
        receipt["unfixed_words"] += left
        receipt["rows"].append({
            "line_id": str(row.get("line_id") or ""),
            "before": text, "after": fixed, "unfixed": left,
        })
        log.warning("[stray_script] %s: %d wrong-alphabet word(s), %d left",
                    row.get("line_id") or "<no line_id>", len(words), left)
    meta[RECEIPT_KEY] = receipt
    return receipt


__all__ = ["RECEIPT_KEY", "STRAY_SCRIPT_FLAG", "repair", "stray_spans"]
