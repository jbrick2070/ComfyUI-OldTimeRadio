"""Words written in the wrong alphabet.

A small writer model sometimes drops another script into a line: Cyrillic and
Greek letters inside a Hindi name, or a whole Hindi cast name in Bengali
letters (both seen on live episodes, 2026-11). The line still reads as text, so
nothing else notices, and the viewer sees it in captions and credits.

For the episode languages written in their own script (Hindi, Japanese,
Mandarin) Python finds those words, the model rewrites each one, and Python
puts back only a rewrite that is wholly in the episode's script. Latin letters
are allowed -- acronyms and English names are ordinary in all three -- except
an English word written in small letters on its own ("nights" opening a Hindi
line), which the writer left untranslated. My Story keeps its words: they may
be the listener's own.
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

#: An untranslated English word is at least this long; shorter ones are units.
_MIN_ENGLISH_WORD = 3
#: More than this many in one line is an untranslated sentence, which respelling
#: word by word would only garble; it is left as written.
_MAX_ENGLISH_WORDS = 2
#: Small-letter runs that are units or the head of a web address.
_NOT_WORDS = frozenset({
    "ghz", "khz", "kph", "mhz", "min", "mph", "rpm", "sec",
    "ftp", "http", "https", "www",
})
#: Rows that are spoken. A music row's prompt is English on purpose.
_SPEECH_ROLES = frozenset({"announcer", "character"})
#: Banks whose words may be the listener's own, where English stays as typed.
_KEEPS_ENGLISH = frozenset({"my_story"})

#: Japanese and Chinese have no spaces, so a whole foreign word ("アニメ" in a
#: Chinese line, "한국어" in a Japanese one) looks like a stray; only a fragment
#: this short is taken out there when the model cannot respell it.
_MAX_UNSPACED_DROP = 2

_JOINERS = "‌‍"
_MAX_REPLACEMENT_CHARS = 40
_MAX_WORDS_PER_ROW = 8
#: Asks per episode. Wrong-alphabet words are rare; a script full of them is
#: not one this pass can mend, and it must not hold the render up.
_MAX_ROWS_PER_EPISODE = 6


def _is_symbol_letter(ch: str) -> bool:
    """Greek letters and the unit signs that Unicode files as letters (micro,
    ohm, ordinals): ordinary notation in all three languages."""
    return (unicodedata.name(ch, "").startswith(("GREEK", "OHM", "MICRO"))
            or ch in "\u00aa\u00ba")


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

    Greek letters and unit signs are notation and are left alone, except
    inside a Hindi word or as a whole Greek word there; so is one foreign
    letter standing alone or beside Latin letters only."""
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
        # Without spaces a Greek letter always touches native text, so there
        # it is judged run by run below. Hindi spaces its notation off.
        if (iso in _SPACED and not native and len(foreign) <= 2
                and all(_is_symbol_letter(word[i]) for i in foreign)):
            continue
        if len(foreign) < 2 and not native:
            continue
        if iso in _SPACED:
            found.append((start, end))
            continue
        first = len(found)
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
        found[first:] = [
            (a, b) for a, b in found[first:]
            if not all(_is_symbol_letter(c) for c in text[a:b] if _is_letter(c))]
    return found


def english_spans(text: str, iso: str) -> "list[tuple[int, int]]":
    """English words in small letters standing alone in a native-script line.

    A capital marks a name or a title, and a small word beside one belongs to
    it ("Romeo and Juliet"), so neither is returned. Nor is a piece of an
    address or of a code with a digit in it."""
    if iso not in _OTRCDN._SCRIPTS or not any(
            _is_letter(ch) and unicodedata.name(ch, "").startswith(
                _OTRCDN._SCRIPTS[iso]) for ch in text):
        return []
    # Latin runs, not words: Japanese and Chinese put no space around them.
    spans = []
    for index, ch in enumerate(text):
        # An accent typed as its own mark belongs to the letter before it.
        accent = (spans and spans[-1][1] == index
                  and unicodedata.name(ch, "").startswith("COMBINING"))
        if not (accent or unicodedata.name(ch, "").startswith("LATIN")):
            continue
        if spans and spans[-1][1] == index:
            spans[-1] = (spans[-1][0], index + 1)
        else:
            spans.append((index, index + 1))

    def _beside_a_name(index: int, other: int) -> bool:
        if not 0 <= other < len(spans):
            return False
        low, high = sorted((index, other))
        between = text[spans[low][1]:spans[high][0]]
        word = text[slice(*spans[other])]
        return word[:1].isupper() and not between.strip(" '-")

    # Short words count toward a sentence even though none is rewritten alone.
    if sum(1 for start, end in spans
           if end - start > 1 and text[start:end].isascii()
           and text[start:end].islower()) > _MAX_ENGLISH_WORDS:
        return []
    found = []
    for index, (start, end) in enumerate(spans):
        word = text[start:end]
        if not (len(word) >= _MIN_ENGLISH_WORD and word.isascii()
                and word.isalpha() and word.islower()
                and word not in _NOT_WORDS):
            continue
        before, after = text[start - 1:start], text[end:end + 2]
        if (before and before in ".@/_-0123456789") or (
                after and after[0] in "@/_-0123456789"):
            continue
        if text[:start].rstrip()[-1:].isdigit():  # "5 km", "60 mph"
            continue
        if after[:1] == "." and after[1:].isascii() and after[1:].isalnum():
            continue
        if _beside_a_name(index, index - 1) or _beside_a_name(index, index + 1):
            continue
        found.append((start, end))
    return found


def _merged(spans) -> "list[tuple[int, int]]":
    """The spans in order, with any that overlap joined into one."""
    out: "list[tuple[int, int]]" = []
    for start, end in sorted(spans):
        if out and start < out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _keeps_native_letters(original: str, replacement: str, iso: str) -> bool:
    """The letters the writer did type in the episode's script survive, in
    order: a rewrite that drops them is a different word, not a respelling."""
    # Decomposed, so a letter with a dot below matches either way of typing it.
    rest = iter(unicodedata.normalize("NFD", replacement))
    return all(
        ch in rest for ch in unicodedata.normalize("NFD", original)
        if _is_letter(ch)
        and unicodedata.name(ch, "").startswith(_OTRCDN._SCRIPTS[iso]))


def _acceptable(replacement: str, iso: str, original: str) -> bool:
    """A respelling of ``original``: wholly in the episode's script, letters
    only, and about the size of the word it replaces."""
    if not replacement or len(replacement) > min(
            _MAX_REPLACEMENT_CHARS, max(12, 3 * len(original))):
        return False
    if replacement.count(" ") > 1:
        return False
    if not _keeps_native_letters(original, replacement, iso):
        return False
    allowed = _OTRCDN._SCRIPTS[iso] + _EXTRA_LETTERS.get(iso, ())
    marks = _OTRCDN._ALLOWED_MARKS.get(iso, set())
    if not any(_is_letter(ch) for ch in replacement):
        return False
    return all(ch == " " or ch in marks or ch in _JOINERS
               or (_in_word(ch)
                   and unicodedata.name(ch, "").startswith(allowed))
               for ch in replacement)


def _host_word(text: str, start: int, end: int) -> str:
    """The whole word a span sits in, so a two-letter fragment is shown to the
    model in its place ("رز" inside "フランドرز")."""
    while start > 0 and _in_word(text[start - 1]):
        start -= 1
    while end < len(text) and _in_word(text[end]):
        end += 1
    return text[start:end]


def _without_foreign_letters(word: str, iso: str) -> str:
    """``word`` with the letters of other scripts, and the marks on them,
    taken out. Used only when the model could not respell it and the word
    keeps letters of its own script: a clipped name is still readable, and
    letters the voice and the font cannot handle are not."""
    out, dropping = [], False
    for ch in word:
        if _is_letter(ch):
            dropping = _is_foreign(ch, iso)
        elif not unicodedata.category(ch).startswith("M"):
            dropping = False
        if not dropping:
            out.append(ch)
    return "".join(out)


def _ask(text: str, words: "list[str]", iso: str, *, meta: Any, names: "list[str]",
         slot_fn: Callable[..., str], hosts: "list[str] | None" = None) -> "dict[int, str]":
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
            + "\n".join(f"{i}. {word}" + (f" (inside {hosts[i - 1]})"
                                            if hosts and hosts[i - 1] != word else "")
                         for i, word in enumerate(words, 1)))

    def _usable(item: _Word) -> bool:
        return (1 <= item.n <= len(words)
                and _acceptable(item.word.strip(), iso, words[item.n - 1]))

    def _check(reply: _Rewrites) -> "str | None":
        if any(item.n == 0 for item in reply.words):
            return "number the words from 1, as they are listed"
        if any(_usable(item) for item in reply.words):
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
    # Counted from zero, every rewrite would land one word early, so the whole
    # reply is void.
    if any(item.n == 0 for item in result.words):
        return accepted
    for item in result.words:
        if _usable(item):
            accepted.setdefault(item.n, item.word.strip())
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
    #: A name misspelled once is usually misspelled again.
    known: "dict[str, str]" = {}
    asks = 0
    keeps_english = str(meta.get("source_bank") or "") in _KEEPS_ENGLISH

    def _faults(row: MutableMapping, line: str) -> "list[tuple[int, int]]":
        spoken = str(row.get("speaker_role") or "") in _SPEECH_ROLES
        extra = (english_spans(line, iso)
                 if spoken and not keeps_english else [])
        return _merged(stray_spans(line, iso) + extra)

    # Wrong-alphabet rows ask first, so English words cannot use up the asks.
    rows = sorted(
        led_data.get("lines") or [],
        key=lambda r: not (isinstance(r, MutableMapping)
                           and isinstance(r.get("text"), str)
                           and stray_spans(r["text"], iso)))
    for row in rows:
        if not isinstance(row, MutableMapping):
            continue
        # The source's own words and Python's own facts are not the writer's.
        if PROTECTED_ROW_FLAGS & set(row.get("compose_flags") or ()):
            continue
        text = row.get("text")
        if not isinstance(text, str):
            continue
        spans = _faults(row, text)[:_MAX_WORDS_PER_ROW]
        if not spans:
            continue
        words = [text[a:b] for a, b in spans]
        accepted = {n: known[w] for n, w in enumerate(words, 1) if w in known}
        asked = [(n, w) for n, w in enumerate(words, 1) if n not in accepted]
        if asked and slot_fn is not None and asks < _MAX_ROWS_PER_EPISODE:
            asks += 1
            try:
                replies = _ask(
                    text, [w for _n, w in asked], iso, meta=meta,
                    names=names, slot_fn=slot_fn,
                    hosts=[_host_word(text, *spans[n - 1]) for n, _w in asked])
            except Exception as exc:  # noqa: BLE001 -- the row ships flagged
                log.warning("[stray_script] the rewrite failed (%s)",
                            type(exc).__name__)
                replies = {}
            for position, (number, word) in enumerate(asked, 1):
                if position in replies:
                    accepted[number] = known[word] = replies[position]
        fixed = text
        dropped = []
        for number in range(len(spans), 0, -1):
            start, end = spans[number - 1]
            if number in accepted:
                fixed = fixed[:start] + accepted[number] + fixed[end:]
                continue
            host = _host_word(fixed, start, end)
            if not any(_is_letter(ch) and not _is_foreign(ch, iso)
                       and not unicodedata.name(ch, "").startswith("LATIN")
                       for ch in host):
                continue
            if iso not in _SPACED and sum(
                    _is_letter(ch) for ch in fixed[start:end]) > _MAX_UNSPACED_DROP:
                continue
            # Unrespelled letters inside a word of the episode's own script.
            kept = _without_foreign_letters(fixed[start:end], iso)
            if kept != fixed[start:end]:
                dropped.append(fixed[start:end])
                fixed = fixed[:start] + kept + fixed[end:]
        if fixed != text:
            set_line_text_metrics(row, fixed)
        left = len(_faults(row, fixed))
        if left or dropped:
            flags = list(row.get("compose_flags") or [])
            if STRAY_SCRIPT_FLAG not in flags:
                row["compose_flags"] = flags + [STRAY_SCRIPT_FLAG]
        receipt["fixed_words"] += len(accepted)
        receipt["unfixed_words"] += left
        receipt["rows"].append({
            "line_id": str(row.get("line_id") or ""),
            "before": text, "after": fixed, "unfixed": left,
            "dropped": dropped,
        })
        log.warning("[stray_script] %s: %d wrong-alphabet word(s), %d left",
                    row.get("line_id") or "<no line_id>", len(words), left)
    meta[RECEIPT_KEY] = receipt
    return receipt


__all__ = ["RECEIPT_KEY", "STRAY_SCRIPT_FLAG", "english_spans", "repair",
           "stray_spans"]
