"""Structural parser for the scifi_news_pro whole-play markup.

Python validates only delimiter order, nonempty fields, scene numbering, and
closed-roster identity. Ordinary authored casing, Unicode names, punctuation,
quotes, parentheses, brackets, line count, and coda style are preserved and
never influence acceptance. Transport whitespace around rows and delimiters is
not part of spoken prose.

The parser never repairs or rewrites a spoken word. A structurally malformed
artifact may receive a bounded same-story format repair upstream.
"""
from __future__ import annotations

import enum
import re
from dataclasses import dataclass, replace

try:
    from ._otr_text_metrics import canonical_word_count
except ImportError:  # pragma: no cover -- flat test/standalone load
    from _otr_text_metrics import canonical_word_count  # type: ignore

__all__ = [
    "NewsProParseDefect",
    "ParseDefect",
    "ParsedLine",
    "ParsedScene",
    "ParsedScript",
    "SpeakerRoster",
    "build_speaker_roster",
    "normalize_scifi_news_pro_markup_text",
    "least_lost",
    "parse_scifi_news_pro_markup",
    "render_defects",
    "speaker_identity_key",
]

ANNOUNCER_NAME = "ANNOUNCER"

# --- line classifiers (structural delimiters; first match wins) -------------
_RE_TITLE = re.compile(r"^TITLE:\s*(.+)$", re.IGNORECASE)
_RE_MUSIC = re.compile(r"^MUSIC:\s*(.+)$", re.IGNORECASE)
_RE_SCENE = re.compile(r"^SCENE\s+(\d{1,2}):\s*(.+)$", re.IGNORECASE)
#: ``SCENE 1 continues: the same room`` -- a heading, not somebody called "SCENE 1
#: continues", which is what the speaker grammar would make of it.
_RE_SCENE_WORDED = re.compile(r"^SCENE\s+\d{1,2}\b([^:]*):\s*(.+)$", re.IGNORECASE)
#: How a finished sentence ends, closing quotes and brackets included.
_RE_SENTENCE_END = re.compile("[.!?\u2026\u2014\u3002\uff01\uff1f\u0964][\"'\u201d\u2019)\\]*_\u300d]*$")
#: ``SCENE 1 - Bo: We have to leave.`` -- what stands between the number and the colon.
_RE_DASHED_NAME = re.compile("\\s*[-\u2013\u2014]\\s*(.+?)\\s*")
_RE_CODA = re.compile(r"^CODA:\s*(.+)$", re.IGNORECASE)
#: THE TERMINAL DELIMITER DOES NOT DEMAND A PERIOD NOBODY ASKED FOR
#: (PBUG-20260815-03).
#:
#: A pattern that required ``END.`` would let a bare ``END`` fall past it, past
#: ``_RE_SPEAKER`` (which needs a colon), onto ``BAD_LINE_SHAPE`` -- and because
#: ``on_end`` never fired, the end-of-text check would then add ``MISSING_END``
#: too: TWO reported defects, ONE missing character.
#:
#: FOUR ACCEPTED FORMS, and no more: ``END``, ``END.``, ``[END]``, ``[END.]``.
#: The bracketed pair is admitted because the lane's own house style brackets
#: transport elsewhere, and the bold-unwrap path (shape 4) already delivers
#: ``**END**`` here as a bare ``END``.
#:
#: WHAT STAYS A LOUD DEFECT, deliberately: an UNPAIRED bracket (``[END`` or
#: ``END]``), anything with trailing content (``END. Fade out.``), and any
#: content-bearing variant. Widening a terminal delimiter into "anything
#: containing END" is how a structural marker stops being structural -- the
#: point of this grammar is that the parser can tell the end of the script from
#: a line of dialogue about endings.
_RE_END = re.compile(r"^(?:END\.?|\[END\.?\])\s*$", re.IGNORECASE)
_RE_SPEAKER = re.compile(r"^([^:\r\n]+):\s*(\S(?:.*\S)?)$")


#: The ONLY emphasis markers this canonicalizer will remove, longest first so
#: ``**`` is tried before ``*``. A CLOSED grammar on purpose (kibitz r1): a
#: general Markdown sanitizer would be exactly the "silent massaging" the ladder
#: exists to prevent. Backticks, headings, bullets and HTML stay LOUD defects.
_TRANSPORT_MARKERS = ("**", "__", "*", "_")

#: The structural delimiters a WHOLE-LINE emphasis wrapper is allowed to hide.
#: Shape 4 (below) unwraps only when the result matches one of these, so the
#: rule stays "balanced emphasis around TRANSPORT is transport" rather than
#: becoming a general Markdown sanitizer. Ordered as the parser tries them.
_TRANSPORT_CLASSIFIERS = (_RE_TITLE, _RE_MUSIC, _RE_SCENE, _RE_CODA, _RE_END)


def _is_transport(line: str) -> bool:
    """True iff ``line`` is one of the structural delimiters."""
    return any(rx.match(line) for rx in _TRANSPORT_CLASSIFIERS)


def _family_balanced(inner: str, marker: str) -> bool:
    """Both LENGTHS of ``marker``'s family are balanced inside ``inner``.

    THE DEFECT THIS CLOSES (QA, 2026-08-03). The first shape-4 draft asked
    ``inner.count(marker) % 2 == 0``, which cannot tell ``*`` from ``**``
    because one is a substring of the other. A single unclosed ``**`` is TWO
    ``*`` characters, so it counted as EVEN and passed; a lone ``*`` inside a
    ``**`` wrapper was invisible to a ``"**"`` substring count and also passed.
    Measured escapes, each verified to reach an accepted field:

        *SCENE 5: **bold thing*            -> SCENE 5: **bold thing
        **SCENE 5: a *lonely marker here** -> SCENE 5: a *lonely marker here
        _SCENE 5: __vault door_            -> SCENE 5: __vault door

    Those strays land in ``parsed.title`` and ``scenes[].setting``, which feed
    the final title override and the shot-direction description -- exactly the
    "silently rewritten into accepted prose carrying a stray marker" outcome
    this module's docstring promises never happens.

    Count the DOUBLE form first, remove it, then count what single characters
    remain. A legitimately nested pair (``The **vault** deep``) still passes.
    """
    long_form = marker[0] * 2
    if inner.count(long_form) % 2:
        return False
    return inner.replace(long_form, "").count(marker[0]) % 2 == 0


def _canonicalize_transport_line(line: str) -> "tuple[str, tuple[str, ...]]":
    """Strip a BALANCED emphasis wrapper from a structural label. Report it.

    WHY IT EXISTS. A local model may wrap its markup in Markdown --
    ``**TITLE:** ...``, ``**ANNOUNCER:** ...``, ``**END.**``. Every classifier
    here is ``^``-anchored, so a decorated line misses ``_RE_TITLE`` and then
    MATCHES the ``_RE_SPEAKER`` catch-all, whose group(1) becomes a character
    literally named ``**TITLE``. That is not in the cast, so each such line
    raises UNKNOWN_SPEAKER *and* SKELETON_BREAK.

    WHAT IS AND IS NOT AUTHORSHIP. ``_normalize_line`` already owns "transport"
    normalization, and emphasis wrapped around a DELIMITER is transport: it
    carries no story. Emphasis inside a spoken line IS authorship and is left
    byte-identical -- ``**BO NI:** Hello **world**`` canonicalizes to
    ``BO NI: Hello **world**``, keeping the payload's own markers.

    BALANCED ONLY. Four recognized shapes:

        <M>LABEL:<M> payload   ->  LABEL: payload      (wrapper spans the colon)
        <M>LABEL<M>: payload   ->  LABEL: payload      (wrapper before the colon)
        <M>TOKEN<M>            ->  TOKEN               (standalone, e.g. END.)
        <M>LABEL: payload<M>   ->  LABEL: payload      (wrapper spans the LINE)

    SHAPE 4. A model may write its structure as whole-line markdown --
    ``**SCENE 5: The vault**``, ``**MUSIC**``, ``**CODA**``,
    ``**TITLE: ...**``. The wrapper spans label AND payload, so shapes 1-3 all
    miss: the body opens with a space after the colon (not the marker) and the
    label does not end with the marker. The line then falls to the
    ``_RE_SPEAKER`` catch-all and produces a character literally named
    ``**SCENE 5``, i.e. ``UNKNOWN_SPEAKER`` on every attempt until the markup
    ladder exhausts.

    Shape 4 is ORDERED LAST and GATED ON TRANSPORT. Last, because checked
    earlier it would mangle the case this function exists to preserve:
    ``**BO NI:** Hello **world**`` also starts and ends with ``**``, and a naive
    outer strip yields ``BO NI:** Hello **world``. Gated, because unwrapping
    anything whose result is not a structural delimiter would turn this closed
    grammar into the general Markdown sanitizer the ladder exists to prevent --
    so ``**She turns: the room is empty**`` is left ALONE and stays loud.

    It also requires the REMAINDER to carry an EVEN number of that marker, so a
    line like ``**BO NI: Hello **world**`` (unbalanced interior) is never
    silently rewritten into accepted prose carrying a stray marker.

    An unbalanced, mixed or payload-internal marker is NOT touched and stays a
    loud defect. Roster-independent by design: it never consults the cast, so a
    genuinely unknown speaker still reaches UNKNOWN_SPEAKER after decoration is
    removed, and the closed-roster diagnostic keeps its meaning.

    **DO NOT "FIX" A STRAY UNMATCHED LEADING MARKER HERE.** It is the obvious
    next step -- ``*Ada: Hello`` misses the roster only because of one stray
    ``*`` -- and it was proposed and REJECTED on 2026-08-12 (PBUG-20260812-03),
    for two reasons:

    * it breaks this function's contract. Balanced, transport-only, malformed
      stays loud. Stripping unmatched decoration is the general Markdown
      sanitizer the paragraphs above exist to refuse.
    * **it would silently disarm the repair note that DOES fix this.** Strip the
      marker from ``*SFX:`` and you get ``SFX:`` -- still not a roster name, so
      still UNKNOWN_SPEAKER, but it no longer LOOKS like a stage direction. The
      writer's ``_standalone_stage_direction_repair_note`` keys on exactly that
      shape, so it would stop firing and the ladder would fall back to the
      generic instruction that already burned four attempts on a live leg.

    The stray-marker case is handled where it belongs: the writer's repair rung
    checks the decorated label against the roster and tells the model to restore
    the canonical label while keeping the dialogue.

    Returns ``(line, notes)``; every removal is reported, never hidden.
    """
    s = str(line).strip()
    if not s:
        return s, ()
    for marker in _TRANSPORT_MARKERS:
        if not s.startswith(marker):
            continue
        body = s[len(marker):]
        colon = body.find(":")
        if colon < 0:
            # standalone token -- the whole line is wrapped (``**END.**``)
            if body.endswith(marker):
                inner = body[:-len(marker)].strip()
                if inner:
                    return inner, (
                        "removed balanced %s around standalone %r"
                        % (marker, inner),)
            return s, ()
        label, rest = body[:colon], body[colon + 1:]
        if rest.startswith(marker):                     # <M>LABEL:<M> payload
            out = (label + ":" + rest[len(marker):]).strip()
            return out, ("removed balanced %s around label %r (wrapper spanned "
                         "the colon)" % (marker, label.strip()),)
        if label.endswith(marker):                      # <M>LABEL<M>: payload
            out = (label[:-len(marker)] + ":" + rest).strip()
            return out, ("removed balanced %s around label %r"
                         % (marker, label[:-len(marker)].strip()),)
        # SHAPE 4, LAST and TRANSPORT-GATED -- see the docstring.
        if body.endswith(marker):                       # <M>LABEL: payload<M>
            inner = body[:-len(marker)].strip()
            if inner and _family_balanced(inner, marker) and _is_transport(inner):
                return inner, (
                    "removed balanced %s around whole transport line %r"
                    % (marker, inner),)
        return s, ()
    return s, ()


#: A speaker label that re-states the character's ROLE after the name --
#: "Commander Vance (Space Force Tactician)". The writer does this when the
#: cast card is fresh in its context, and such a line would raise
#: UNKNOWN_SPEAKER against a roster holding the bare name.
_RE_ROLE_PARENTHETICAL = re.compile(r"\s*\([^()]*\)\s*$")


def _strip_role_parenthetical(name: str) -> str:
    """``"Vance (Tactician)"`` -> ``"Vance"``. Strips ONE trailing group.

    Only a TRAILING parenthetical, and only one, so a name that is entirely
    parenthesised or carries an interior group is left alone rather than being
    mangled into something that might collide with a different cast member. The
    caller keeps the exact-match attempt first; this is the fallback.
    """
    stripped = _RE_ROLE_PARENTHETICAL.sub("", str(name)).strip()
    return stripped or str(name).strip()


# --- speaker identity: ONE matcher, shared with the writer -------------------
#
# WHY THIS LIVES HERE AND WHY IT IS THE ONLY COPY (Bug Bible 12.132, verify
# condition 3). The "is this label a cast member" rule exists once: the
# writer's `_resolves_to_cast` asks the roster built here, with no ladder or
# identity key of its own. That is not a style complaint:
# `_resolves_to_cast` decides whether the repair rung tells the model
# "restore this real character's label" or "fold or omit this row", so a
# parser that accepts a label the note believes is illegal instructs the
# model to DELETE A LINE THE PARSER WOULD HAVE TAKEN.
#
# THE LAYER MATTERS. `_canonicalize_transport_line` above normalizes LINE TEXT
# and is deliberately closed -- it feeds `normalize_scifi_news_pro_markup_text`,
# whose output is hashed into the receipt, and its dated refusal
# (PBUG-20260812-03) still stands there. Everything below normalizes only a
# LOOKUP CANDIDATE. It never edits the line, never reaches the hashed artifact,
# and on failure the defect still carries the RAW supplied label -- which is
# exactly what keeps `_standalone_stage_direction_repair_note` firing on
# `*SFX`. The apparent conflict between the refusal and Bible 12.132 is a
# layer confusion; resolved by putting the normalization here.


def speaker_identity_key(value: str) -> str:
    """Case/spacing-insensitive speaker identity; display text stays canonical.

    THE one identity rule. The writer imports this rather than restating it.
    """
    return " ".join(str(value).split()).casefold()


#: Titles that may precede a name. A CLOSED set on purpose -- an open
#: "first token is an honorific" heuristic would treat a one-word character
#: name as a title and alias the character to nothing.
_HONORIFICS = frozenset((
    "dr", "doctor", "mr", "mrs", "ms", "miss", "prof", "professor",
    "capt", "captain", "cmdr", "commander", "sgt", "sergeant",
    "lt", "lieutenant", "col", "colonel", "gen", "general",
    "adm", "admiral", "maj", "major", "sr", "sister", "fr", "father",
    "rev", "reverend", "chief", "officer", "agent", "sir", "dame",
    "lady", "lord", "madam", "madame", "detective", "inspector",
    "nurse", "coach", "judge", "mayor", "governor", "senator",
))

#: The emphasis markers a LABEL may be wearing, longest first so ``**`` is
#: tried before ``*``. Same closed family as ``_TRANSPORT_MARKERS`` -- a label
#: is not a licence to run a general Markdown sanitizer either.
_LABEL_MARKERS = ("**", "__", "*", "_")

_RE_TRAILING_COMMA_CLAUSE = re.compile(r",[^,]*$")


def _strip_label_decoration(label: str) -> str:
    """Remove emphasis markers wrapping a speaker LABEL. Candidate only.

    ``**DR. CHEN**`` -> ``DR. CHEN``; ``**ANNOUNCER`` -> ``ANNOUNCER``.

    UNMATCHED LEADING MARKERS ARE STRIPPED HERE, and that does NOT reopen
    PBUG-20260812-03. That refusal protects `_canonicalize_transport_line`,
    which rewrites the line and the hashed artifact, and its second stated
    reason was that stripping there would disarm the stage-direction repair
    note. Neither applies at this layer: nothing is rewritten, and an
    unresolvable candidate still reports the RAW label, so ``*SFX`` still
    reaches the note looking exactly like a stage direction.
    """
    token = str(label).strip()
    changed = True
    while changed and token:
        changed = False
        for marker in _LABEL_MARKERS:
            if token.startswith(marker) and len(token) > len(marker):
                token = token[len(marker):].strip()
                changed = True
                break
            if token.endswith(marker) and len(token) > len(marker):
                token = token[:-len(marker)].strip()
                changed = True
                break
    return token or str(label).strip()


def _strip_trailing_delivery_tag(label: str) -> str:
    """``"ELI, whispering"`` -> ``"ELI"``. Strips ONE trailing comma clause.

    A DELIVERY TAG IS NOT THE ONLY THING A COMMA MEANS, which is why this can
    never run before the exact match. ``DR. ORION NINE, SENIOR SIGNAL ANALYST``
    is a legal CANONICAL roster label carrying a comma (and a passing test in
    `tests/test_scifi_news_pro_markup.py`), so the exact rung claims it first
    and this function is never consulted for it. Here it only ever proposes a
    candidate, and a candidate that hits nothing changes nothing.
    """
    token = str(label).strip()
    if "," not in token:
        return token
    stripped = _RE_TRAILING_COMMA_CLAUSE.sub("", token).strip()
    return stripped or token


def _label_candidates(label: str) -> "tuple[str, ...]":
    """Ordered lookup candidates for ``label``; the RAW label is always first.

    Breadth-first over the three strippers so single-defect labels resolve
    before compound ones, and so a compound label like
    ``**DR. CHEN**, urgent`` -- decoration AND a delivery tag, a shape the
    local models really emit -- is reachable by composing them in either
    order without hard-coding a sequence.
    """
    ordered: "list[str]" = []
    seen: "set[str]" = set()
    frontier = [" ".join(str(label).split())]
    while frontier:
        current = frontier.pop(0)
        key = speaker_identity_key(current)
        if not current or key in seen:
            continue
        seen.add(key)
        ordered.append(current)
        for strip in (_strip_role_parenthetical,
                      _strip_trailing_delivery_tag,
                      _strip_label_decoration):
            nxt = strip(current)
            if nxt and speaker_identity_key(nxt) not in seen:
                frontier.append(nxt)
    return tuple(ordered)


def _proposed_aliases(name: str) -> "tuple[str, ...]":
    """Short forms a script writer would plausibly use for ``name``.

    CLOSED and structural -- never fuzzy. ``test_unknown_speaker_is_hard_no_remap``
    pins "no near-miss remap" as deliberate policy, and an edit-distance rule
    would merge a genuinely invented character as readily as it fixes a typo.
    Every form here is a SUBSTRING-BY-TOKEN of the canonical name.

    ``Dr. Haorong Chen`` -> ``Dr. Chen``, ``Chen``, ``Haorong``
    ``DR. ORION NINE, SENIOR SIGNAL ANALYST`` -> ``DR. ORION NINE``, ``DR. NINE``,
    ``NINE``, ``ORION``
    """
    full = " ".join(str(name).split())
    if not full:
        return ()
    out: "list[str]" = []
    head = full.split(",", 1)[0].strip()
    if head and head != full:
        out.append(head)          # the name proper, role clause dropped
    words = head.split()
    honorific = ""
    if len(words) > 1 and words[0].rstrip(".").casefold() in _HONORIFICS:
        honorific = words[0]
        words = words[1:]
    if len(words) >= 2:
        # A SURNAME IS NOT ALWAYS ONE WORD, and assuming it was cost a live
        # episode (2026-08-24). This took `words[-1]`, so
        # `Dr. Domitilla Del Vecchio` proposed `Vecchio` and never
        # `Del Vecchio` -- the model used the surname a person would use, the
        # roster could not express it, the label went unresolved, and salvage
        # minted a second character for someone already in the cast. Same hole
        # for `van Helsing`, `de Gaulle`, `von Braun`, `Mac Alister`.
        #
        # TRAILING n-grams, not ALL n-grams. A surname is a SUFFIX of the name,
        # so `Del Vecchio` and `Vecchio` are proposed while `Domitilla Del` --
        # a contiguous n-gram nobody would ever use as a label -- is not.
        # Over-proposing is not free: every junk alias is another chance to
        # collide with a real character and be suppressed by the ambiguity
        # guard, which would lose a GOOD alias to protect a fake one.
        #
        # Still CLOSED, still structural, still SUBSTRING-BY-TOKEN: every form
        # below is a contiguous run of the canonical name's own tokens. No
        # edit distance, no particle vocabulary to keep one culture short.
        for start in range(1, len(words)):
            suffix = " ".join(words[start:])
            if honorific:
                out.append(f"{honorific} {suffix}")
            out.append(suffix)
        out.append(words[0])          # the given name on its own
    elif len(words) == 1 and honorific:
        out.append(words[0])
    return tuple(dict.fromkeys(w for w in out if w))


class SpeakerRoster:
    """The ONE authority on whether a supplied label names a cast member.

    Built once per parse and shared with the writer's repair rung, so the
    parser and the note can never disagree about what is a legal speaker.

    THE LADDER, and exact identity ALWAYS wins first: a roster that genuinely
    carries parentheses, commas or asterisks matches itself before any relaxed
    rung runs.

    THE AMBIGUITY GUARD IS THE WHOLE SAFETY ARGUMENT. An alias enters the index
    only if EXACTLY ONE cast member proposes it and it collides with no exact
    key. When two members claim one alias, NEITHER gets it -- both degrade to
    exact-only and their short-form lines fail loudly, exactly as they do
    today. Suppression, never a coin flip: silently merging two characters
    would mis-cast a voice and corrupt the ledger, which is far worse than the
    refusal it replaces.
    """

    def __init__(self, cast_names, extra_aliases=None) -> None:
        self.cast_names = tuple(str(name).strip() for name in cast_names)
        self.exact: "dict[str, str]" = {
            speaker_identity_key(ANNOUNCER_NAME): ANNOUNCER_NAME,
        }
        self.blank_labels = 0
        self.ambiguous_labels: "list[tuple[str, str]]" = []
        #: Salvage-adopted strangers only, keyed by identity. Held SEPARATE
        #: from `exact` because reverse containment (`adopt`) may run against
        #: these and must never run against the locked cast.
        self._adopted: "dict[str, str]" = {}
        for name in self.cast_names:
            key = speaker_identity_key(name)
            if not key:
                self.blank_labels += 1
                continue
            prior = self.exact.get(key)
            if prior is not None:
                self.ambiguous_labels.append((prior, name))
                continue
            self.exact[key] = name

        claims: "dict[str, set[str]]" = {}
        for name in self.exact.values():
            if name == ANNOUNCER_NAME:
                continue
            for spoken_label in _proposed_aliases(name):
                claims.setdefault(
                    speaker_identity_key(spoken_label), set()).add(name)
        # AUTHORED ALIASES, from the model that invented the cast (operator
        # 2026-08-24: deterministic token rules are "too strict and may not
        # catch edge cases"). They are ADDITIVE and arrive as DATA -- the
        # parser stays pure, so one script always parses one way -- and they
        # are held to exactly the same ambiguity guard below. An alias naming
        # nobody on the roster is dropped rather than trusted.
        for owner, aliases in dict(extra_aliases or {}).items():
            canonical = self.exact.get(speaker_identity_key(owner))
            if canonical is None or canonical == ANNOUNCER_NAME:
                continue
            for spoken_label in aliases or ():
                key = speaker_identity_key(spoken_label)
                if key:
                    claims.setdefault(key, set()).add(canonical)
        self.aliases: "dict[str, str]" = {}
        self.suppressed_aliases: "tuple[str, ...]" = tuple(sorted(
            key for key, owners in claims.items()
            if len(owners) > 1 or key in self.exact))
        for key, owners in claims.items():
            if len(owners) == 1 and key not in self.exact:
                self.aliases[key] = next(iter(owners))
        #: Alias keys owned by the LOCKED cast. Frozen here, before any
        #: salvage adoption can touch `self.aliases`, because `adopt()` must
        #: be able to tell "an alias a real cast member already owns" from
        #: "an alias another stranger claimed". Without this distinction it
        #: would delete the former, which silently erases a locked character --
        #: see the guard in `adopt`.
        self._locked_alias_keys: "frozenset[str]" = frozenset(self.aliases)

    def adopt(self, name: str) -> str:
        """Register a SALVAGE-ADOPTED speaker and return the name their line
        belongs to -- which may be a stranger adopted EARLIER.

        RETURNS a name because adoption is BIDIRECTIONAL. Registering forward
        only was order-dependent, and the kibitz r1 panel (Cursor and Opus,
        independently) caught it in the first cut of this method:
        `_proposed_aliases('ELOTWIZ')` is EMPTY -- one token, no honorific --
        so `DR. MICHAEL ELOTWIZ` arriving first adopts a person whose surname
        resolves, but `ELOTWIZ` arriving FIRST adopts a person with no aliases
        at all, and the longer label then matches nothing and mints a SECOND
        stranger. Measured on the real parser: long-then-short gave one
        speaker, short-then-long gave two. Same script, different order,
        different cast.

        So the reverse direction is checked too: if a proposed alias of the
        NEW label is already an ADOPTED name, the new label is another way of
        naming that same stranger.

        ADOPTED NAMES ONLY, never the locked cast, and that restriction is
        load-bearing. Locked names are authoritative and their aliases are
        already registered forward at construction; running containment
        backwards against them would let a script's `Dr. Michael Chen` swallow
        a locked `Chen` who is a different character. Strangers have no such
        authority -- they exist only because the parser could not place them --
        so collapsing two spellings of one stranger loses nothing.

        THE DEFECT THIS CLOSES (live, 2026-08-24). Adoption recorded the new
        character in `p.adopted` and never told the roster, so the roster the
        NEXT label is resolved against still did not contain them. A model
        that mislabelled one character twice therefore minted TWO strangers,
        not one. Two real characters arrived at casting as four speakers and a
        finished episode was discarded.

        So the typo half of that failure was never "unresolvable by policy"
        at all. The typo makes ONE stranger, which is unavoidable and honest;
        the missing write-back is what split that stranger in two, and that
        is a plain bug.

        SAME RUNGS, SAME GUARD, NO NEW POLICY. The adopted name goes in as an
        exact key and its `_proposed_aliases` forms go through the identical
        ambiguity check the locked cast uses -- an alias claimed by two
        characters is registered for NEITHER, and an alias that collides with
        any exact name loses. No fuzzy matching is introduced or implied.
        """
        canonical = " ".join(str(name).split())
        key = speaker_identity_key(canonical)
        if not key:
            return canonical
        settled = self.exact.get(key)
        if settled is not None:
            return settled

        # REVERSE CONTAINMENT, adopted strangers only -- see the docstring.
        # Exactly one claimant, or nothing: two adopted strangers both
        # answering to this label is precisely the ambiguity the forward guard
        # refuses, and it is refused identically here.
        claimants = {
            owner for owner in (
                self._adopted.get(speaker_identity_key(label))
                for label in _proposed_aliases(canonical)
            ) if owner
        }
        if len(claimants) == 1:
            existing = next(iter(claimants))
            self.exact[key] = existing
            return existing

        self.exact[key] = canonical
        self._adopted[key] = canonical
        # An alias this new name would claim, but which is already an exact
        # name or already claimed by someone else, must NOT be stolen.
        for label in _proposed_aliases(canonical):
            alias_key = speaker_identity_key(label)
            if not alias_key or alias_key in self.exact:
                continue
            # A LOCKED MEMBER'S ALIAS IS NEVER STOLEN AND NEVER DELETED.
            #
            # If the ambiguity branch below deleted ANY contested alias,
            # adopting a stranger called `PROFESSOR CHEN` would erase locked
            # `Dr. Haorong Chen`'s own `Chen` alias; his later `CHEN:` line
            # would then resolve to nothing and be adopted as a THIRD identity,
            # and the locked doctor would vanish from his own episode -- with
            # ZERO defects raised.
            #
            # A stranger simply does not get to contest it: skipping leaves
            # the locked owner's claim intact, which is what "locked names are
            # authoritative" has to mean at THIS seam too, not only in the
            # reverse-containment check above.
            if alias_key in self._locked_alias_keys:
                continue
            prior = self.aliases.get(alias_key)
            if prior is None:
                self.aliases[alias_key] = canonical
            elif prior != canonical:
                # Two STRANGERS contesting it: neither gets it, exactly as the
                # constructor's guard decides for the locked cast.
                del self.aliases[alias_key]
        return canonical

    def resolve(self, supplied: str) -> "tuple[str | None, str]":
        """``(canonical_name_or_None, how)``. Never raises, never rewrites."""
        candidates = _label_candidates(supplied)
        for index, candidate in enumerate(candidates):
            hit = self.exact.get(speaker_identity_key(candidate))
            if hit is not None:
                return hit, ("exact" if index == 0
                             else f"normalized {candidate!r}")
        for candidate in candidates:
            hit = self.aliases.get(speaker_identity_key(candidate))
            if hit is not None:
                return hit, f"alias {candidate!r}"
        return None, "unresolved"

    def names_a_cast_member(self, supplied: str) -> bool:
        """Whether ``supplied`` resolves at all -- the writer's question."""
        return self.resolve(supplied)[0] is not None


def build_speaker_roster(cast_names, extra_aliases=None) -> SpeakerRoster:
    """Public constructor; the writer calls this rather than rebuilding it."""
    return SpeakerRoster(cast_names, extra_aliases)


#: LABELS THAT NAME A SOUND, NOT A PERSON. A CLOSED vocabulary.
#:
#: THE RULE IS THE WORD, NOT THE PUNCTUATION (operator, 2026-08-24: *"they
#: should not chunk off dialogue, we should just never do any SFX"*). Dropping
#: any DECORATED unresolvable label would be wrong: ``(SOMEONE NEW): I have
#: something to say.`` is a character the model invented, wearing brackets, WITH
#: DIALOGUE IN IT. Dropping it would delete a real spoken line -- the one thing
#: salvage exists to prevent. Decoration is not evidence that something is not
#: a person.
#:
#: A cue word IS that evidence. ``SFX: a door slams`` carries no dialogue: it
#: describes a sound, and this pipeline HAS NO SOUND EFFECTS (no `[SFX: ...]`
#: ledger token, no SFX bed subsystem), so a cue row can only ever become a
#: character reading a stage direction aloud in their own voice.
#:
#: MUSIC is absent on purpose -- it is a real structural delimiter with its own
#: classifier, and listing it here would be dead code.
_SOUND_CUE_LABELS = frozenset((
    "sfx", "s f x", "sound", "sounds", "sound effect", "sound effects",
    "soundeffect", "sound fx", "fx", "foley", "effect", "effects",
    "env", "environment", "ambience", "ambient", "ambiance", "atmos",
    "atmosphere", "noise", "stinger", "cue", "sound cue", "audio",
    "sfx cue", "background", "bg",
))


def _undecorated_speaker_name(label: str) -> str:
    """A display name fit for a cast row, a caption and a credit line.

    ``(SOMEONE NEW)`` -> ``SOMEONE NEW``; ``**THORNE**`` -> ``THORNE``.
    Falls back to the original if stripping would leave nothing, because a
    nameless character is worse than a decorated one.
    """
    bare = _strip_label_decoration(str(label).strip()).strip("()[]<>*_ \t")
    bare = " ".join(bare.split())
    return bare or " ".join(str(label).split())


def _is_sound_cue_label(label: str) -> bool:
    """``SFX``/``*SFX*``/``[ENV]`` -> True. ``(SOMEONE NEW)`` -> False.

    Only ever consulted AFTER the resolver has failed, so a real cast member
    -- decorated or not -- has already resolved and can never reach this.
    Decoration is stripped first so the cue is recognised however it is
    dressed, but the VERDICT comes from the vocabulary alone.
    """
    # Brackets and parentheses are stripped here as well as emphasis markers,
    # because a cue is written every one of these ways in the wild:
    # ``SFX:``, ``*SFX:``, ``[SFX]:``, ``(sound)``. This is a local strip for
    # a VOCABULARY TEST only -- it proposes nothing to the roster and cannot
    # admit anybody.
    bare = _strip_label_decoration(str(label).strip()).strip("()[]<>*_ \t")
    # A cue label is the word itself, not a sentence that mentions it.
    return speaker_identity_key(bare) in _SOUND_CUE_LABELS


def _normalize_line(line: str) -> "tuple[str, tuple[str, ...]]":
    """Normalize transport whitespace and balanced label emphasis.

    Authored content is untouched: see :func:`_canonicalize_transport_line` for
    the exact, closed grammar and why a spoken word can never be rewritten."""
    return _canonicalize_transport_line(line)


def normalize_scifi_news_pro_markup_text(text: str) -> str:
    """Return the parser's normalized proof artifact.

    SHARES ``_canonicalize_transport_line`` WITH THE PARSER ON PURPOSE (kibitz
    r1 MUST-FIX 3). This text is what ``normalized_source``, its sha256 and the
    proof map are built from, while ``_normalize_line`` decides classification.
    Two independent normalizers would let the accepted script diverge from the
    artifact hashed beside it -- a receipt describing a document nobody parsed."""
    return "\n".join(
        _canonicalize_transport_line(raw)[0] for raw in str(text).splitlines())


class NewsProParseDefect(enum.Enum):
    """Defect classes for the markup ladder (doc section 6, exact set)."""

    MISSING_TITLE = "MISSING_TITLE"
    DUPLICATE_TITLE = "DUPLICATE_TITLE"
    # Missing END is structural. Every retry uses the same provider-capacity
    # contract; the parser never infers a word/token shortfall.
    MISSING_END = "MISSING_END"
    CONTENT_AFTER_END = "CONTENT_AFTER_END"
    BAD_LINE_SHAPE = "BAD_LINE_SHAPE"
    UNKNOWN_SPEAKER = "UNKNOWN_SPEAKER"
    SCENE_ORDER = "SCENE_ORDER"
    EMPTY_SCENE = "EMPTY_SCENE"
    SKELETON_BREAK = "SKELETON_BREAK"
    CAST_MEMBER_SILENT = "CAST_MEMBER_SILENT"
    MULTIPLE_CODA = "MULTIPLE_CODA"


@dataclass(frozen=True)
class ParseDefect:
    """One collected defect: class + human detail + 1-based source line."""

    code: NewsProParseDefect
    detail: str = ""
    line_no: "int | None" = None

    def __str__(self) -> str:
        where = f" (line {self.line_no})" if self.line_no is not None else ""
        detail = f": {self.detail}" if self.detail else ""
        return f"{self.code.value}{detail}{where}"


@dataclass(frozen=True)
class ParsedLine:
    """One constituent spoken line with canonical roster identity."""

    speaker: str
    text: str


@dataclass(frozen=True)
class ParsedScene:
    n: int
    setting: str
    lines: "tuple[ParsedLine, ...]"


@dataclass(frozen=True)
class ParsedScript:
    title: str
    music_open: str
    music_inter: "tuple[tuple[int, str], ...]"  # (scene_after, cue_text)
    music_close: str
    announcer_intro: "tuple[str, ...]"
    scenes: "tuple[ParsedScene, ...]"
    announcer_outro: "tuple[str, ...]"
    coda: str
    character_word_count: int
    announcer_word_count: int
    # Retained for receipt compatibility.
    #
    # SPEAKER RESOLUTIONS DO NOT BELONG HERE. `_parsed_payload` SEALS this
    # field, and the seal is re-verified by re-parsing the raw source. When
    # this was written the seal check parsed against a SMALLER roster than the
    # build (the speakers in the output), so a label could reach its character
    # by a different RUNG and the receipt STRING differed. The check now
    # re-parses against `FinalDraft.cast_roster`, the build's own roster
    # (2026-10-14), but the rule stands: a seal must depend on the script, not
    # on how the parser got there.
    normalizations: "tuple[str, ...]" = ()
    #: How each non-exact speaker label reached its character. A RECEIPT, and
    #: deliberately OUTSIDE the sealed payload for the reason above.
    speaker_resolutions: "tuple[str, ...]" = ()
    #: Speakers admitted by salvage that the locked roster did not contain.
    #: The producer owns giving each one a voice and a cast row.
    adopted_speakers: "tuple[str, ...]" = ()
    #: Rows salvage discarded, and locked cast who never spoke. Empty on every
    #: honest parse -- a non-empty value means the episode was salvaged.
    dropped_rows: "tuple[str, ...]" = ()


def render_defects(defects: "tuple[ParseDefect, ...]") -> str:
    """Full defect list as structural-retry quotable text (one per line)."""
    return "\n".join(f"- {d}" for d in defects)


def _wc(text: str) -> int:
    return canonical_word_count(text)


# --- state machine states ----------------------------------------------------
_EXPECT_TITLE, _PREAMBLE, _SCENES, _POSTAMBLE, _DONE = range(5)


class _Parse:
    """Mutable walk state (module-private; the public surface is pure)."""

    def __init__(self, cast_names, extra_aliases=None, salvage=False) -> None:
        self.state = _EXPECT_TITLE
        self.defects: "list[ParseDefect]" = []
        self.roster = SpeakerRoster(cast_names, extra_aliases)
        self.cast_names = self.roster.cast_names
        self.resolutions: "list[str]" = []
        self.salvage = bool(salvage)
        self.adopted: "list[str]" = []
        self.dropped: "list[str]" = []
        for _ in range(self.roster.blank_labels):
            self.skeleton("cast roster contains a blank speaker label")
        for prior, name in self.roster.ambiguous_labels:
            self.skeleton(
                f"cast roster labels {prior!r} and {name!r} are "
                "ambiguous under case-insensitive identity"
            )
        self.title: "str | None" = None
        self.title_first = True
        self.music_open: "str | None" = None
        self.music_inter: "list[tuple[int, str]]" = []
        self.lines_at_last_cue = 0        # spoken in its scene when it came
        self.not_played: "list[str]" = []
        self.music_close: "str | None" = None
        self.intro: "list[str]" = []
        self.scenes: "list[tuple[int, str, list[ParsedLine]]]" = []
        self.outro: "list[str]" = []
        self.coda: "str | None" = None
        self.saw_end = False

    def defect(self, code: NewsProParseDefect, detail: str = "",
               line_no: "int | None" = None) -> None:
        self.defects.append(ParseDefect(code, detail, line_no))

    def skeleton(self, detail: str, line_no: "int | None" = None) -> None:
        self.defect(NewsProParseDefect.SKELETON_BREAK, detail, line_no)

    def misplaced(self, detail: str, no: "int | None", kept: str) -> None:
        """A row that is all there but in the wrong place, or there twice. An honest
        parse refuses it and the writer is asked to repair it. Salvage keeps it as
        ``kept`` says, and the receipt says so."""
        if self.salvage:
            where = "end of the script" if no is None else f"line {no}"
            self.resolutions.append(f"{where}: {detail} -- {kept}")
        else:
            self.skeleton(detail, no)

    # -- per-shape handlers ---------------------------------------------------

    def on_title(self, text: str, no: int) -> None:
        if self.title is not None:
            if self.salvage:
                self.dropped.append(f"line {no}: second TITLE: {text[:80]}")
                return
            self.defect(NewsProParseDefect.DUPLICATE_TITLE, text, no)
            return
        self.title = text
        if self.state != _EXPECT_TITLE:
            self.title_first = False
        self.state = max(self.state, _PREAMBLE)

    def on_music(self, text: str, no: int) -> None:
        if self.state in (_EXPECT_TITLE, _PREAMBLE):
            self.state = max(self.state, _PREAMBLE)
            if self.music_open is None:
                if self.intro:
                    self.misplaced(
                        "opening MUSIC must come before the announcer intro",
                        no, "played first all the same")
                self.music_open = text
            else:
                # A cue between the introduction and SCENE 1 is ordinary radio and no
                # fault worth a second writing. The ledger has one opening cue, so
                # this one is not played, which is all a repair ever did about it
                # (11 of 22 refused Qwen4 first drafts, 2026-12-31).
                self.not_played.append(
                    f"line {no}: second opening MUSIC cue not played: {text[:80]}")
        elif self.state == _SCENES:
            self.music_inter.append((self.scenes[-1][0], text))
            self.lines_at_last_cue = len(self.scenes[-1][2])
        elif self.state == _POSTAMBLE:
            if self.coda is None:
                self.skeleton("closing MUSIC must come after the CODA", no)
            if self.music_close is None:
                self.music_close = text
            else:
                self.misplaced("extra MUSIC line in the postamble", no,
                               "left out; the first one closes the show")

    def _close_scene(self, no: "int | None") -> None:
        if self.scenes and not self.scenes[-1][2]:
            if self.salvage:
                # A heading nobody speaks under is not a scene. Its music stays,
                # after the scene before it.
                n, setting, _lines = self.scenes.pop()
                if self.music_inter and self.music_inter[-1][0] == n and self.scenes:
                    self.lines_at_last_cue = len(self.scenes[-1][2])
                self.music_inter = [(max(1, n - 1) if at == n else at, cue)
                                    for at, cue in self.music_inter]
                self.dropped.append(f"scene without a spoken line: {setting[:80]}")
                return
            self.defect(NewsProParseDefect.EMPTY_SCENE,
                        f"SCENE {self.scenes[-1][0]} has no spoken lines", no)

    def _check_preamble_complete(self, no: int) -> None:
        if self.salvage:
            return                       # both may still come; asked at the END
        if self.music_open is None:
            self.skeleton("opening MUSIC line missing", no)
        if not self.intro:
            self.skeleton("announcer intro missing", no)

    def on_scene(self, n: int, setting: str, no: int) -> None:
        if self.state == _POSTAMBLE and not self.salvage:
            self.skeleton("SCENE header after the announcer outro began", no)
            return
        if self.state in (_EXPECT_TITLE, _PREAMBLE):
            self._check_preamble_complete(no)
            self.state = _SCENES
        else:
            if self.state == _POSTAMBLE and self.scenes:
                # Salvage: the play goes on, so what looked like its end was not.
                self.state = _SCENES
                if self.music_close is not None:
                    self.music_inter.append((self.scenes[-1][0], self.music_close))
                    self.music_close = None
            self._close_scene(no)
        expected = (self.scenes[-1][0] + 1) if self.scenes else 1
        if n != expected:
            detail = f"SCENE {n} where SCENE {expected} was expected"
            if self.salvage:
                self.resolutions.append(f"line {no}: {detail} -- numbered {expected}")
                n = expected
            else:
                self.defect(NewsProParseDefect.SCENE_ORDER, detail, no)
        self.scenes.append((n, setting, []))

    def on_worded_scene(self, line: str, words: str, setting: str, no: int) -> None:
        """A heading that says more than its number: the drama goes on under it.
        Unless it is a cast member's name and a whole sentence; then the row is
        their line."""
        dashed = _RE_DASHED_NAME.fullmatch(words)
        speaker = dashed.group(1) if dashed else ""
        if (speaker and self.roster.names_a_cast_member(speaker)
                and _RE_SENTENCE_END.search(setting)):
            if self.salvage:
                self.resolutions.append(f"line {no}: scene number before {speaker!r} ignored")
                self.on_speaker(speaker, setting, no)
            else:
                self.defect(NewsProParseDefect.BAD_LINE_SHAPE,
                            f"{line[:80]} -- a scene number does not belong on a "
                            "spoken line", no)
            return
        number = (self.scenes[-1][0] + 1) if self.scenes else 1
        if self.salvage:
            self.resolutions.append(f"line {no}: {line[:80]!r} -- read as SCENE {number}")
        else:
            self.defect(NewsProParseDefect.BAD_LINE_SHAPE,
                        f"{line[:80]} -- a new scene is headed 'SCENE {number}: "
                        "<setting>' and nothing else; the same scene needs no "
                        "second heading", no)
            if self.state == _POSTAMBLE:
                return
        self.on_scene(number, setting, no)

    def on_coda(self, text: str, no: int) -> None:
        if self.coda is not None:
            if self.salvage:
                # Both are the announcer's: the earlier one is spoken with the outro.
                self.resolutions.append(
                    f"line {no}: a second CODA; the first is kept with the outro")
                self.outro.append(self.coda)
                self.coda = text
                return
            self.defect(NewsProParseDefect.MULTIPLE_CODA, text, no)
            return
        if self.state in (_EXPECT_TITLE, _PREAMBLE):
            self.skeleton("CODA before any scene", no)
            self.state = _PREAMBLE
        elif self.state == _SCENES:
            self._close_scene(no)
            # In salvage the outro may be collected already, or still come below
            # the CODA. A genuinely absent one is reported at the END.
            if not self.salvage:
                self.skeleton("announcer outro missing before the CODA", no)
            self.state = _POSTAMBLE
        self.coda = text

    def _borrow_missing_music(self) -> None:
        """Salvage only: a show whose opening or closing cue is missing. A cue played
        after the last spoken line was meant as the close; failing that, the show's
        theme comes back. A script with no cue at all is refused."""
        if self.music_close is None and self.music_inter and self.scenes:
            at, cue = self.music_inter[-1]
            if at == self.scenes[-1][0] and self.lines_at_last_cue == len(self.scenes[-1][2]):
                self.music_inter.pop()
                self.music_close = cue
                self.resolutions.append("the last music cue closes the show")
        if self.music_close is None and self.music_open is not None:
            self.music_close = self.music_open
            self.resolutions.append("no closing MUSIC; the opening cue returns")
        if self.music_open is None and self.music_close is not None:
            self.music_open = self.music_close
            self.resolutions.append("no opening MUSIC; the closing cue opens too")

    def on_end(self, no: "int | None") -> None:
        self.saw_end = True
        if self.state == _SCENES or self.salvage:
            self._close_scene(no)
        if self.salvage:
            self._borrow_missing_music()
            if self.music_open is None:
                self.skeleton("opening MUSIC line missing", no)
            if not self.intro:
                self.skeleton("announcer intro missing", no)
        if not self.scenes:
            self.skeleton("no scenes before END.", no)
        if not self.outro:
            self.skeleton("announcer outro missing", no)
        if self.coda is None:
            self.skeleton("CODA missing", no)
        if self.music_close is None:
            self.skeleton("closing MUSIC line missing", no)
        self.state = _DONE

    def on_speaker(self, name: str, text: str, no: int) -> None:
        supplied_name = " ".join(name.split())
        # ONE MATCHER (`SpeakerRoster.resolve`), shared with the writer's
        # repair rung. Exact identity wins first; the relaxed rungs -- role
        # parenthetical, emphasis decoration, trailing delivery tag, and the
        # unambiguous alias index -- only ever propose a lookup candidate.
        #
        # THE DEFECT KEEPS THE RAW LABEL. Bible 12.132 asks for exactly this:
        # normalize before comparing, but report what the model actually wrote,
        # so `_standalone_stage_direction_repair_note` still sees `*SFX` as a
        # stage direction and a reader can tell a formatting artifact from a
        # genuinely absent roster entry.
        canonical_name, how = self.roster.resolve(supplied_name)
        if canonical_name is None:
            if _is_sound_cue_label(supplied_name):
                # A SOUND CUE IS NEVER A CHARACTER, in salvage or out of it.
                # THIS PIPELINE HAS NO SOUND EFFECTS (no ledger token, no SFX
                # subsystem), so a cue row can only become a character reading a
                # stage direction aloud in their own voice, or an SFX row in a
                # ledger that has nowhere to put one.
                #
                # DROPPED, NOT ADOPTED, and it costs no dialogue: a cue row
                # describes a sound, it does not speak. Rows that DO carry
                # dialogue -- including a character the model invented -- are
                # adopted below and keep every word.
                #
                # Deliberately NOT gated on salvage. An SFX row must never
                # reach the ledger by any path, and on the honest path this
                # still reports UNKNOWN_SPEAKER via the fall-through below,
                # so the repair rung is still told to fix it.
                if self.salvage:
                    self.dropped.append(
                        f"line {no}: sound cue, not a character: "
                        f"{supplied_name}")
                    return
            if self.salvage and (self.title is None or self.state == _POSTAMBLE):
                # Outside the show a new name is the writer talking about its
                # script ("Note: I kept every row."), not a character.
                self.dropped.append(
                    f"line {no}: outside the show: {supplied_name}: {text[:60]}")
                return
            if self.salvage:
                # ADOPTION (operator, 2026-08-24): "sometimes a wrong name
                # populated but shouldn't kill the whole episode." A speaker
                # the roster cannot place is a character the model wrote, so
                # in salvage the episode KEEPS the line and the character is
                # admitted for real -- the producer deals them a voice and
                # they reach the ledger. A slightly wrong name in a delivered
                # episode beats a perfect refusal, which is THE LAW: an audit
                # may improve a story, it may never fail one.
                # ADOPT THE UNDECORATED FORM. The label arrives wearing
                # whatever the model put on it, and that name becomes a real
                # CAST ROW -- it reaches the voice deal, the ledger, the
                # captions and the credits. Adopting `(SOMEONE NEW)` verbatim
                # would print the brackets in the credit roll and read as a
                # broken episode rather than a salvaged one. The raw label is
                # still recorded in the receipt line below, so the adoption
                # stays traceable to exactly what the model wrote.
                # TELL THE ROSTER, and take back the name it settled on.
                # Without this the adopted character is unfindable by their own
                # surname and the next mention mints ANOTHER stranger; the
                # RETURN value is what makes it order-independent, attaching a
                # longer label to a stranger already adopted under a shorter
                # one -- see `SpeakerRoster.adopt`.
                canonical_name = self.roster.adopt(
                    _undecorated_speaker_name(supplied_name))
                if canonical_name not in self.adopted:
                    self.adopted.append(canonical_name)
                self.resolutions.append(
                    f"line {no}: speaker {supplied_name!r} ADOPTED as "
                    f"{canonical_name!r} -- not on the locked roster; "
                    "admitted as a speaking character")
            else:
                self.defect(
                    NewsProParseDefect.UNKNOWN_SPEAKER, supplied_name, no
                )
                canonical_name = supplied_name
        elif how != "exact":
            # Every non-exact resolution is receipted, never hidden.
            self.resolutions.append(
                f"line {no}: speaker {supplied_name!r} resolved to "
                f"{canonical_name!r} by {how}")
        if canonical_name == ANNOUNCER_NAME:
            if self.state in (_EXPECT_TITLE, _PREAMBLE):
                self.state = max(self.state, _PREAMBLE)
                self.intro.append(text)
            elif self.state == _SCENES:
                if self.salvage and not self.intro and not any(
                        lines for _n, _s, lines in self.scenes):
                    # Nobody has spoken yet: it is the introduction, below the first
                    # scene's heading.
                    self.resolutions.append(
                        f"line {no}: ANNOUNCER introduction below the SCENE heading "
                        "kept as the introduction")
                    self.intro.append(text)
                    return
                if self.salvage:
                    # THE FRAME STAYS OPEN IN SALVAGE. A mid-scene ANNOUNCER
                    # row would otherwise close the story frame, and every later
                    # character line would become "after the last scene". Here
                    # the outro text is KEPT (the ledger needs a non-empty
                    # outro) but the scenes stay open, so the drama that follows
                    # still lands.
                    self.outro.append(text)
                    return
                self._close_scene(no)
                self.state = _POSTAMBLE
                self.outro.append(text)
            elif self.state == _POSTAMBLE:
                if self.coda is not None:
                    if self.salvage:
                        # A SIGN-OFF BELOW THE CODA IS STILL FRAME TEXT
                        # (PBUG-20261028-01). The announcer speaks the outro
                        # and the CODA alike, so the line keeps its voice and
                        # its words and is spoken with the outro, ahead of the
                        # CODA -- the one order the ledger can carry, since
                        # the producer appends the factual close after the
                        # CODA. Receipted, never hidden.
                        self.resolutions.append(
                            f"line {no}: ANNOUNCER line after the CODA kept "
                            "with the announcer outro, ahead of the CODA")
                    else:
                        self.skeleton("ANNOUNCER line after the CODA", no)
                self.outro.append(text)
            return
        # character line
        if self.state in (_EXPECT_TITLE, _PREAMBLE):
            if self.salvage:
                # IMPLICIT SCENE (operator, 2026-08-24 -- "you never know
                # what crazy stuff a model will throw at the parser").
                # Salvage must not depend on recognizing which SPECIFIC way
                # a scene header failed to parse -- a bare "SCENE 1:", a
                # bracketed "SCENE [1]:", or any shape nobody has seen yet
                # all land here the same way: real dialogue, no scene ever
                # opened for it to belong to. Without this, salvage refused
                # every one of them outright ("no scene contains a spoken
                # line"), because `self.scenes` stayed empty regardless of
                # how much real dialogue followed. Open an implicit scene 1
                # from the first placeable line, the same way an unresolved
                # speaker is ADOPTED rather than dropped -- this is a
                # RECEIPT, not a defect, so it does not block salvage the
                # way `self.skeleton(...)` would.
                self._check_preamble_complete(no)
                self.resolutions.append(
                    f"line {no}: character line ({canonical_name}) arrived "
                    "before any SCENE header parsed -- salvage opened an "
                    "implicit SCENE 1"
                )
                self.scenes.append((1, "", []))
                self.state = _SCENES
                self.scenes[-1][2].append(
                    ParsedLine(speaker=canonical_name, text=text)
                )
                return
            self.skeleton(
                f"character line ({canonical_name}) before SCENE 1", no
            )
            self.state = _PREAMBLE
        elif self.state == _SCENES:
            self.scenes[-1][2].append(
                ParsedLine(speaker=canonical_name, text=text)
            )
        elif self.state == _POSTAMBLE:
            detail = f"character line ({canonical_name}) after the last scene"
            if self.salvage and self.scenes:
                self.resolutions.append(f"line {no}: {detail} -- kept in that scene")
                self.scenes[-1][2].append(
                    ParsedLine(speaker=canonical_name, text=text))
                return
            self.skeleton(detail, no)


def _cut_off(row: str) -> bool:
    """Did the writer run out of room in the middle of this last row? A MUSIC cue needs
    no full stop, and a script without capitals (Thai, Arabic) may not write one."""
    if _RE_MUSIC.match(row) or _RE_SENTENCE_END.search(row):
        return False
    letters = [c for c in row if c.isalpha()]
    return not letters or letters[-1].lower() != letters[-1].upper()


def _copies(rows: "list[str]", plain: "list[str]") -> "list[list[str]]":
    """The reply, split where a script starts again: at a TITLE below a scene."""
    copies, start, in_scenes = [], 0, False
    for i, row in enumerate(plain):
        if _RE_SCENE_WORDED.match(row):
            in_scenes = True
        elif in_scenes and _RE_TITLE.match(row):
            copies.append(rows[start:i])
            start, in_scenes = i, False
    return copies + [rows[start:]]


def least_lost(scripts: "list[ParsedScript]") -> int:
    """Which of several rescued readings to perform: none with under three quarters of
    the longest one's words (a lost scene is worse than a lost row), then the fewest
    rows lost, the fewest moved, the latest. A line said thirty times counts once, or
    a writer stuck in a loop would be the longest."""
    words = [sum(len(text.split()) for text in
                 {line.text for scene in script.scenes for line in scene.lines})
             for script in scripts]
    return min(range(len(scripts)), key=lambda i: (
        4 * words[i] < 3 * max(words),
        len(scripts[i].adopted_speakers) + len(scripts[i].dropped_rows),
        len(scripts[i].speaker_resolutions),
        -i))


def parse_scifi_news_pro_markup(text: str, cast_names, extra_aliases=None,
                                salvage: bool = False) -> (
        "tuple[ParsedScript | None, tuple[ParseDefect, ...]]"):
    """Parse whole-play scifi_news_pro markup against the legal cast.

    ``cast_names`` is the treatment's canonical display-name roster;
    ANNOUNCER is implicitly legal. Matching ignores case and repeated spacing,
    while the returned artifact uses the canonical roster spelling.
    Returns ``(ParsedScript, ())`` on a clean parse or ``(None, defects)``
    with EVERY defect collected. Pure: no I/O, no mutation of arguments,
    never rewrites a spoken word.

    ``extra_aliases`` maps a canonical roster name to additional labels the
    cast's own author says it will use for that character. Additive, and held
    to the same ambiguity guard as the derived ones.

    ``salvage`` IS NOT A LOOSER PARSER -- IT IS THE LAST RUNG OF THE PRODUCER.
    It is False for every honest attempt, and the writer turns it on only when
    the repair ladder has already spent its attempts and the alternative is
    delivering NO EPISODE. Operator, 2026-08-24: *"accepts sometimes a wrong
    name populated but shouldn't kill the whole episode."* In salvage:

    * a speaker the roster cannot place is ADOPTED as a real character
      (``script.adopted_speakers``) rather than refused;
    * an unlabelled row is DROPPED and recorded (``script.dropped_rows``)
      rather than refused -- this is the one place the module may discard a
      row, and it discards only rows that name no speaker and therefore
      cannot be performed by anyone;
    * a mid-scene ANNOUNCER row keeps its text but does not close the frame;
    * a row that is there but in the wrong place, there twice, or misnumbered is
      kept or left out with a receipt (``script.speaker_resolutions``);
    * a missing opening or closing MUSIC cue is taken from the show's own cues;
    * a last row that was cut off, a second copy of the script, and what the writer
      says about it after the end are left out.

    Everything else still refuses. Salvage writes no spoken word: it cannot invent
    a TITLE, an introduction, an outro, a CODA or a scene, so a draft with no story
    in it still fails loudly.
    """
    rows = str(text).splitlines()
    cut_off = ""
    if salvage:
        plain = [_normalize_line(row.strip())[0] for row in rows]
        copies = _copies(rows, plain)
        if len(copies) > 1:
            # Written more than once in one reply. One of them is the episode.
            scripts = [script for script, _why in (
                parse_scifi_news_pro_markup("\n".join(copy), cast_names, extra_aliases,
                                            salvage=True) for copy in copies)
                if script is not None]
            if scripts:
                script = scripts[least_lost(scripts)]
                return replace(script, dropped_rows=script.dropped_rows + (
                    f"the script was written {len(copies)} times; one copy is used",)), ()
        last = max((i for i, row in enumerate(plain) if row), default=-1)
        if (last >= 0 and not any(_RE_END.match(row) for row in plain)
                and _cut_off(plain[last])):
            cut_off = f"line {last + 1}: cut off in mid-row: {plain[last][:80]}"
            rows = rows[:last]
    p = _Parse(cast_names, extra_aliases, salvage)
    if cut_off:
        p.dropped.append(cut_off)
    normalizations: "list[str]" = []
    for no, raw in enumerate(rows, start=1):
        line = raw.strip()
        if not line:
            continue
        if p.state == _DONE:
            if p.salvage:
                p.dropped.append(f"line {no}: after the END: {line[:80]}")
                continue
            p.defect(NewsProParseDefect.CONTENT_AFTER_END, line[:80], no)
            continue
        line, notes = _normalize_line(line)
        normalizations.extend(f"line {no}: {n}" for n in notes)
        if not line:
            continue  # the whole line was decoration
        m = _RE_TITLE.match(line)
        if m:
            p.on_title(m.group(1).strip(), no)
            continue
        m = _RE_MUSIC.match(line)
        if m:
            p.on_music(m.group(1).strip(), no)
            continue
        m = _RE_SCENE.match(line)
        if m:
            p.on_scene(int(m.group(1)), m.group(2).strip(), no)
            continue
        m = _RE_SCENE_WORDED.match(line)
        if m:
            p.on_worded_scene(line, m.group(1), m.group(2).strip(), no)
            continue
        m = _RE_CODA.match(line)
        if m:
            p.on_coda(m.group(1).strip(), no)
            continue
        if _RE_END.match(line):
            p.on_end(no)
            continue
        m = _RE_SPEAKER.match(line)
        if m:
            p.on_speaker(m.group(1), m.group(2).strip(), no)
            continue
        if p.salvage:
            # An unlabelled row names no speaker, so no voice can perform it
            # and no ledger row can own it. In salvage it is dropped and
            # RECORDED rather than allowed to refuse the whole episode.
            p.dropped.append(f"line {no}: {line[:80]}")
            continue
        p.defect(NewsProParseDefect.BAD_LINE_SHAPE, line[:80], no)
        if p.state == _EXPECT_TITLE:
            p.state = _PREAMBLE

    # ---- end-of-text checks -------------------------------------------------
    if p.title is None:
        p.defect(NewsProParseDefect.MISSING_TITLE)
    elif not p.title_first:
        p.misplaced("TITLE is not the first line", None, "used all the same")
    if not p.saw_end and p.salvage:
        # Only the word itself may be missing: a script cut off before its CODA or
        # its outro is refused for those.
        p.resolutions.append("no END line; the script ends where the text does")
        p.on_end(None)
    if not p.saw_end:
        # The missing delimiter is the actionable structural defect. Suppress
        # derivative postamble messages until an END line actually arrives.
        if p.state == _SCENES:
            p._close_scene(None)
        p.defect(NewsProParseDefect.MISSING_END)
    spoken = {ln.speaker for _n, _s, lines in p.scenes for ln in lines}
    for name in p.cast_names:
        if name not in spoken:
            if p.salvage:
                # A locked cast member who never spoke cannot be conjured
                # into speech without authoring dialogue, which is forbidden.
                # In salvage they simply do not appear in this episode; the
                # producer drops their cast row so the ledger's speaker set
                # still matches exactly, with no hole and no silent voice.
                p.dropped.append(f"cast member never spoke: {name}")
                continue
            p.defect(NewsProParseDefect.CAST_MEMBER_SILENT, name)

    if p.salvage and not any(lines for _n, _s, lines in p.scenes):
        # Salvage still refuses a draft with no drama in it. Delivering an
        # episode of nothing is not the operator's "wrong name populated".
        # Checked on SPOKEN LINES, not on whether a SCENE header exists: a
        # draft can open "SCENE 1:" and then contain nothing but unlabelled
        # narration, which salvage drops -- leaving a scene with no drama in
        # it and nobody to perform.
        p.skeleton("salvage cannot proceed: no scene contains a spoken line")

    if p.defects:
        return None, tuple(p.defects)

    character_words = sum(
        _wc(ln.text) for _n, _s, lines in p.scenes for ln in lines)
    announcer_words = (sum(_wc(t) for t in p.intro)
                       + sum(_wc(t) for t in p.outro)
                       + _wc(p.coda or ""))
    script = ParsedScript(
        title=p.title or "",
        music_open=p.music_open or "",
        music_inter=tuple(p.music_inter),
        music_close=p.music_close or "",
        announcer_intro=tuple(p.intro),
        scenes=tuple(ParsedScene(n=n, setting=s, lines=tuple(lines))
                     for n, s, lines in p.scenes),
        announcer_outro=tuple(p.outro),
        coda=p.coda or "",
        character_word_count=character_words,
        announcer_word_count=announcer_words,
        normalizations=tuple(normalizations + p.not_played),
        speaker_resolutions=tuple(p.resolutions),
        adopted_speakers=tuple(p.adopted),
        dropped_rows=tuple(p.dropped),
    )
    return script, ()
