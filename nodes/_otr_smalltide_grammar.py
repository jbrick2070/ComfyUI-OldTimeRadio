"""Schema enforcement for a writer that streams TEXT and has no token mask.

SmallTide (the runtime behind the Qwen4 writer, ``_otr_smalltide_backend``) takes
a prompt string and streams text back. It has no ``response_format`` that binds,
no logit bias and no log-probabilities, so the grammar cannot be applied where the
other local writers apply it, inside the sampler.

It is applied to the stream instead, with the SAME parser: the
``lm-format-enforcer`` ``JsonSchemaParser`` that
``get_cached_transformers_schema_constraint`` builds for every local writer.
:class:`SchemaStream` walks that parser one character at a time over the incoming
text. Legal text passes through unchanged. At the first illegal character the
caller closes the stream and asks the model again from the last COMMITTED text,
so an illegal character never reaches the caller of ``generate()``.

WHY ASKING AGAIN IS ENFORCEMENT AND NOT A GUESS. Drawing from the model until the
draw is legal is rejection sampling: what is kept is the model's own choice among
the legal ones. No value is ever chosen for the model. (It is not token-for-token
what a mask gives: a mask commits a wrong answer's first letters.) Two things are
written without asking. One is text the schema leaves no choice about (the opening
brace, the colon after a key, the rest of a key once only one key fits), exactly
what a mask would force. The other is a KEY the model keeps getting wrong: a prompt
that does not name the schema's keys gets the model's own names for ever, so after
:data:`KEY_TRIES` refusals the next key in schema order is written. Key order means
nothing in JSON, and the value is still the model's.

A number's range is not in this grammar, here or for any other local writer: lmfe
does not read it. The caller validates the finished document, and that catches it.

COMMIT POINTS. White space between tokens is final only once what follows it is: it
is not progress. A key, an enum value, a pattern, a number and an escape are judged
WHOLE: text inside one is held back until it is finished, and a break inside one
goes back to where it started. Committing its legal prefix instead would let the
first few letters of a wrong answer pick the right one (``hero`` from "heroes"
forces "heroic"). A token mask does exactly that, so after :data:`WHOLE_VALUE_TRIES`
whole-value attempts this module does too, which is what guarantees progress.

Pure text and parser state: no torch, no server, no ComfyUI.
"""
from __future__ import annotations

import json

WHITESPACE = " \t\n\r"

#: Whitespace the schema may contain in one run. lmfe's default of 12 refuses a
#: document pretty-printed more than six levels deep, which is a legal document.
MAX_WHITESPACE_RUN = 64

#: Characters one number may take. A model can write digits for ever inside a number
#: (0.3333...), and nothing in a schema stops it.
MAX_NUMBER_CHARS = 32

#: How often one spot is asked for again before the wider settings, and in all.
KEY_TRIES = 3
WHOLE_VALUE_TRIES = 6
MAX_TRIES_PER_SPOT = 24
#: All the asking again one document may cost.
MAX_TRIES_PER_DOCUMENT = 400


class SchemaStreamError(ValueError):
    """The bound constraint is not one this module can read."""


def _parser_of(prefix_allowed_tokens_fn):
    """The character parser inside an lm-format-enforcer prefix function."""
    enforcer = getattr(prefix_allowed_tokens_fn, "token_enforcer", None)
    parser = getattr(enforcer, "root_parser", None)
    if parser is None or not callable(getattr(parser, "add_character", None)):
        raise SchemaStreamError(
            "this writer enforces a schema through lm-format-enforcer's character "
            "parser, and prefix_allowed_tokens_fn carries none")
    return parser


def _tops(parser):
    """The innermost parsing state of every branch the parser still considers."""
    options = getattr(parser, "parsers", None)
    if options is not None:
        for option in options:
            yield from _tops(option)
        return
    stack = getattr(parser, "object_stack", None)
    if stack:
        yield from _tops(stack[-1])
        return
    yield parser


def _waiting_objects(parser):
    """For every object waiting for a key here, ``[(key, characters of it already
    written)]`` in schema order. An opening quote counts as one character. There is
    more than one object when the schema offers a choice of them."""
    from lmformatenforcer.jsonschemaparser import (
        ObjectParsingStage, ObjectParsingState, StringParsingState)

    options = getattr(parser, "parsers", None)
    if options is not None:
        for option in options:
            yield from _waiting_objects(option)
        return
    stack = getattr(parser, "object_stack", None) or []
    if not stack:
        return
    top, prefix = stack[-1], None
    if isinstance(top, ObjectParsingState):
        if top.current_stage == ObjectParsingStage.PARSING_KEY_OR_END:
            owner, prefix, written = top, "", 0
    elif len(stack) > 1 and isinstance(top, StringParsingState):
        owner = stack[-2]
        if (isinstance(owner, ObjectParsingState) and not top.seen_closing_quote
                and owner.current_stage == ObjectParsingStage.PARSING_KEY_VALUE_SEPARATOR):
            prefix, written = top.parsed_string, 1 + len(top.parsed_string)
    if prefix is None or owner.is_dictionary:
        return
    yield [(key, written) for key in owner.schema_object.properties
           if key not in owner.existing_keys and key.startswith(prefix)]


def _barred_in_number(states) -> str:
    """Characters lmfe allows inside a number that the schema or JSON does not:
    a fraction or an exponent in an integer, ``1.e5``, and an exponent long enough
    to read back as infinity."""
    from lmformatenforcer.jsonschemaparser import NumberParsingState

    numbers = [s for s in states if isinstance(s, NumberParsingState)
               and s.parsed_string and not s.seen_whitespace_after_digits]
    if not numbers:
        return ""
    if not any(s.allow_floating_point for s in numbers):
        full = len(numbers[0].parsed_string) >= MAX_NUMBER_CHARS
        return ".eE0123456789" if full else ".eE"
    written = numbers[0].parsed_string
    if len(written) >= MAX_NUMBER_CHARS and written[-1].isdigit():
        return "0123456789.eE"
    if written.endswith("."):
        return "eE"
    exponent = written.lower().partition("e")[2].lstrip("+-")
    return "0123456789" if len(exponent) >= 2 else ""


def _is_full_number(parser) -> bool:
    """True when a number under way has reached :data:`MAX_NUMBER_CHARS`."""
    return any(len(getattr(s, "parsed_string", "") or "") >= MAX_NUMBER_CHARS
               and hasattr(s, "allow_floating_point") for s in _tops(parser))


_HEX = "0123456789abcdefABCDEF"

#: JSON's short escapes for control characters; the rest are written ``\\u00XX``.
_CONTROL = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


def _spelling(char, state) -> str:
    """``char`` as JSON writes it at ``state``. A line break the model put straight
    into a string is the character it means, and an escape is its only legal
    spelling, so it is respelled here; asking again would only get it again."""
    if state[1] and not state[2] and char < " ":
        return _CONTROL.get(char) or "\\u%04x" % ord(char)
    return char


def _escape_allows(escape, char) -> bool:
    r"""May ``char`` follow the unfinished escape ``escape``?

    lmfe judges ``\uXXXX`` one escape at a time. JSON text is Unicode, so half of a
    surrogate pair is refused by the readers downstream: the first half must be
    followed by the second, and the second may not stand alone."""
    size = len(escape)
    if size == 3 and escape[2] in "dD":
        return char in "0123456789abAB"
    if size >= 6:
        return char in ("\\", "u", "dD", "cdefCDEF", _HEX, _HEX)[size - 6]
    return True         # lmfe has already judged it


def _escape_after(escape, char) -> str:
    """The unfinished escape after ``char``, or "" once it is finished."""
    grown = escape + char
    if len(grown) == 2:
        return grown if char == "u" else ""
    if len(grown) == 6:
        return grown if grown[2] in "dD" and grown[3] in "89abAB" else ""
    return "" if len(grown) == 12 else grown


def _count_leading_space(parser, char):
    """lmfe does not count white space at the start of a string, so such a string
    could outgrow its ``maxLength``. Returns the parser with ``char`` counted."""
    from lmformatenforcer.characterlevelparser import UnionParser
    from lmformatenforcer.jsonschemaparser import JsonSchemaParser, StringParsingState

    if isinstance(parser, UnionParser):
        return UnionParser([_count_leading_space(p, char) for p in parser.parsers])
    if isinstance(parser, JsonSchemaParser) and parser.object_stack:
        # add_character built this parser and its stack for us; only the states
        # inside the stack are shared, and those are replaced, not changed.
        parser.object_stack[-1] = _count_leading_space(parser.object_stack[-1], char)
        return parser
    if (isinstance(parser, StringParsingState) and parser.seen_opening_quote
            and not parser.seen_closing_quote and not parser.parsed_string):
        parser = parser._clone()
        parser.parsed_string = char
    return parser


def _is_held_state(state) -> bool:
    """True inside a value that is judged whole: a key, an enum, a pattern, a
    number, or an escape sequence."""
    from lmformatenforcer.jsonschemaparser import (
        ForceStopParser, ListParsingState, NumberParsingState,
        ObjectParsingState, StringParsingState)

    if isinstance(state, StringParsingState):
        return bool(state.seen_opening_quote and not state.seen_closing_quote
                    and (state.allowed_strings or state.regex_parser))
    if isinstance(state, NumberParsingState):
        return bool(state.parsed_string) and not state.seen_whitespace_after_digits
    # A bare word (true, false, null) or an escape: lmfe parses both with its
    # plain string and sequence parsers, never with one of its JSON states.
    return not isinstance(state, (ObjectParsingState, ListParsingState,
                                  ForceStopParser))


class SchemaStream:
    """One JSON document being written, judged character by character.

    ``feed(piece)`` returns the text that became final and whether the piece broke
    the schema. After a break, resume the model from everything returned so far."""

    def __init__(self, prefix_allowed_tokens_fn):
        parser = _parser_of(prefix_allowed_tokens_fn)
        # The config and context belong to this one call (the constraint builder
        # makes them fresh), so widening them here reaches nothing else.
        parser.config.max_consecutive_whitespaces = max(
            MAX_WHITESPACE_RUN, int(parser.config.max_consecutive_whitespaces or 0))
        # A raw control character inside a string is not JSON. The tokenizer's
        # alphabet contains some, because the tokenizer has tokens for them.
        parser.config.alphabet = "".join(
            c for c in parser.config.alphabet if c >= " ")
        parser.context.alphabet_without_quotes = parser.config.alphabet.replace('"', "")
        self._config = parser.config
        self._context = parser.context
        #: (parser, in_string, unfinished escape, last significant character)
        self._state = (parser, False, "", "")
        self._committed_state = self._state
        self._pending = ""
        self.committed = ""
        self.complete = False
        self.tries_here = 0
        self.tries_total = 0

    # -- the grammar ------------------------------------------------------- #

    def _allowed(self, state) -> str:
        parser, in_string, escape, last = state
        allowed = parser.get_allowed_characters()
        if escape:
            return "".join(c for c in allowed if _escape_allows(escape, c))
        if not in_string and last == ",":
            # lmfe accepts a closing bracket straight after a comma. JSON does not.
            allowed = "".join(c for c in allowed if c not in "}]")
        if not in_string:
            barred = _barred_in_number(_tops(parser))
            if barred:
                allowed = "".join(c for c in allowed if c not in barred)
        return allowed

    def _learn(self, char, state) -> bool:
        """Add a character the tokenizer has no single token for (an emoji, a rare
        kanji) to this call's alphabet. True when it could make a difference."""
        if (not state[1] or state[2] or char < " " or char in self._config.alphabet
                or 0xD800 <= ord(char) <= 0xDFFF):
            return False
        self._config.alphabet += char
        if char != '"':
            self._context.alphabet_without_quotes += char
        return True

    def _step(self, state, char):
        """The state after ``char``, or None when the schema refuses it."""
        from lmformatenforcer.exceptions import LMFormatEnforcerException

        if char not in self._allowed(state):
            if not (self._learn(char, state) and char in self._allowed(state)):
                return None
        parser, in_string, escape, last = state
        try:
            parser = parser.add_character(char)
        except LMFormatEnforcerException:
            return None
        if in_string and not escape and char in WHITESPACE:
            parser = _count_leading_space(parser, char)
        if in_string:
            if escape or char == "\\":
                escape = _escape_after(escape, char) if escape else char
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        if char not in WHITESPACE:
            last = char
        return (parser, in_string, escape, last)

    @staticmethod
    def _held(state) -> bool:
        parser, in_string, escape, _last = state
        if escape:
            return True
        tops = list(_tops(parser))
        # Between values the innermost state is a value that has not started yet;
        # only a value under way is held.
        if not in_string and all(getattr(t, "parsed_string", None) == "" for t in tops):
            return False
        return bool(tops) and all(_is_held_state(t) for t in tops)

    def _finished(self, state) -> bool:
        parser, in_string, _escape, _last = state
        return (not in_string and parser.can_end()
                and not self._allowed(state).strip(WHITESPACE))

    # -- the stream -------------------------------------------------------- #

    def _commit(self, text, state, progress=True) -> str:
        self.committed += text
        self._state = self._committed_state = state
        self._pending = ""
        if text and progress:
            self.tries_here = 0
        return text

    def feed(self, piece):
        """Judge one streamed piece. Returns ``(text that became final, broke)``.

        ``complete`` turns True at the closing bracket of the document; anything
        after it in the piece is dropped, as an end-of-text token would drop it."""
        final, broke = "", False
        state = self._state
        written = (c for char in piece for c in _spelling(char, state))
        for char in written:
            following = self._step(state, char)
            if following is None:
                broke = True
                break
            state = following
            self._pending += char
            if self._finished(state):
                final += self._commit(self._pending, state)
                self.complete = True
                return final, False
            if not self._held(state) and (state[1] or char not in WHITESPACE):
                final += self._commit(self._pending, state)
        self._state = state
        if broke:
            if self._pending.strip(WHITESPACE) and not state[2] and (
                    self.tries_here >= WHOLE_VALUE_TRIES or _is_full_number(state[0])):
                # The whole value was asked for often enough: keep the legal part
                # and let the schema narrow the rest, as a token mask would. A
                # number that ran to its limit is kept at once: it is the model's
                # number, and asking again would only write the digits again.
                final += self._commit(self._pending, state)
            self._roll_back()
        return final, broke

    def _roll_back(self):
        self._state = self._committed_state
        self._pending = ""

    def fill(self) -> str:
        """Commit every character the schema leaves no choice about, and return it.

        Called before each request, so the model is only asked where it has a
        choice. Whitespace between tokens is not a choice worth asking about."""
        self._roll_back()
        state, text = self._state, ""
        if self.tries_here >= KEY_TRIES:
            state, text = self._next_key()
        # A character the schema forces is not the model getting anywhere.
        progress = bool(text)
        while not self.complete:
            allowed = set(self._allowed(state))
            if not state[1]:
                allowed -= set(WHITESPACE)
                if state[0].can_end():
                    break           # it may stop here: that is a choice
            if len(allowed) != 1:
                break
            following = self._step(state, next(iter(allowed)))
            if following is None:
                break
            text += next(iter(allowed))
            state = following
            if self._finished(state):
                self.complete = True
        return self._commit(text, state, progress) if text else ""

    def _next_key(self):
        """``(state, text)`` after writing the first unwritten key in schema order, or
        the present state and "" when no object is waiting for a key here. Where the
        schema offers a choice of objects, only a key they all have is written: any
        other would make that choice for the model."""
        objects = list(_waiting_objects(self._state[0]))
        shared = [k for k in objects[0] if all(k in o for o in objects)] if objects else []
        for key, written in shared:
            state, text = self._state, ""
            for char in json.dumps(key, ensure_ascii=False)[written:]:
                state = self._step(state, char)
                if state is None:
                    break
                text += char
            else:
                return state, text
        return self._state, ""

    def end(self):
        """The model stopped by itself. Returns ``(text that became final, broke)``;
        ``broke`` when the document could not end there."""
        if self.complete:
            return "", False
        state = self._state
        if state[1] or not state[0].can_end():
            self._roll_back()
            return "", True
        final = self._commit(self._pending, state)
        self.complete = True
        return final, False

    def keep_pending(self) -> str:
        """Commit held text that is legal so far: the server's own output limit
        ended the request inside a value, and what it wrote counts."""
        return self._commit(self._pending, self._state) if self._pending else ""

    # -- asking again ------------------------------------------------------ #

    def ask_again(self) -> bool:
        """Count one more request for this spot. False when it is used up."""
        self.tries_here += 1
        self.tries_total += 1
        return (self.tries_here < MAX_TRIES_PER_SPOT
                and self.tries_total < MAX_TRIES_PER_DOCUMENT)

    def sampling(self, temperature, top_p, top_k):
        """``(temperature, top_p, top_k)`` for the next request at this spot.

        The caller's own settings first. A spot that keeps failing means the legal
        choices sit outside the nucleus, where a mask would still have reached
        them, so the nucleus opens first and the temperature rises after it. A
        greedy call must sample from its second try on: asking a greedy model the
        same question again returns the same refused answer."""
        tries = self.tries_here
        if tries == 0:
            return temperature, top_p, top_k
        temperature = max(float(temperature or 0.0), 0.3)
        if tries < WHOLE_VALUE_TRIES:
            return temperature, top_p, top_k
        if tries < 2 * WHOLE_VALUE_TRIES:
            return temperature, 1.0, 0
        step = tries - 2 * WHOLE_VALUE_TRIES + 1
        return min(1.8, max(temperature, 0.7) + 0.1 * step), 1.0, 0

    def check(self) -> "str | None":
        """Why the finished document is not JSON, or None when it is."""
        try:
            json.loads(self.committed)
        except ValueError as exc:
            return str(exc)
        return None
