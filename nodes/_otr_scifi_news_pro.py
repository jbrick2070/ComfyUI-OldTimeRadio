"""Fixed-topology scifi_news_pro story producer.

Every requested length follows the same path: source dossier, one pitch,
treatment, factual close, first structurally clean script, narrow same-story
safety cleanup, casting, and proof-backed assembly. Requested and actual word
counts are telemetry only. Prose style, visual vocabulary, and word drift
never replace the accepted story or fail the episode.

Posture: PURE module -- stdlib + pydantic + the shared structured_call
ladder + the scifi_news_pro markup parser + config.cast_pools + _otr_canon. No
ComfyUI imports, no GPU, and NEVER an import of OTR_LedgerScriptWriter
(r4/M3: the runner returns a plain `NewsProTailParts`; the WRITER builds
its own WriterTailContext from the parts, keeping the import graph
acyclic -- pinned by the pure-import test). Every failure raises a
`NewsProError` subclass naming the pass. **No fallback to
legacy_many_pass, ever.**

UTF-8 no BOM. No em-dashes (Windows cp1252 subprocess decode trap).
"""
from __future__ import annotations

try:
    from ._otr_shared import cast_text as _CAST_TEXT
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import cast_text as _CAST_TEXT  # type: ignore

import hashlib
import json
import logging
import math
import random
import re
import unicodedata
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore

try:
    from . import _otr_episode_budget as _OTRB
    from ._otr_structured_call import (
        forward_schema_binding,
        StructuredCallFailedError,
        structured_call,
    )
    from ._otr_repair_prompts import make_dispatching_repair_factory
    from ._otr_text_metrics import canonical_word_count, set_line_text_metrics
    from ._otr_generation_budget import (
        CAPACITY_PHASE_PROMPT_NO_ROOM,
        PromptContextOverflowError,
        ProviderCapacityMessages,
    )
    from ._otr_scifi_p0_contract import (
        MAX_QUOTE_CHARS,
        p0_source_chunks,
    )
    from ._otr_scifi_news_pro_markup import (
        ANNOUNCER_NAME,
        NewsProParseDefect,
        ParseDefect,
        ParsedScript,
        _HONORIFICS,
        _strip_role_parenthetical,
        build_speaker_roster,
        normalize_scifi_news_pro_markup_text,
        parse_scifi_news_pro_markup,
        render_defects,
        speaker_identity_key,
    )
    from . import _otr_canon as _OTRC
    from . import _otr_episode_languages as _EPLANG
    from . import _otr_word_delivery as _OTRWD
except ImportError:  # pragma: no cover -- flat test/standalone load
    import _otr_episode_budget as _OTRB  # type: ignore
    from _otr_structured_call import (  # type: ignore
        forward_schema_binding,
        StructuredCallFailedError,
        structured_call,
    )
    from _otr_repair_prompts import make_dispatching_repair_factory  # type: ignore
    from _otr_text_metrics import (  # type: ignore
        canonical_word_count,
        set_line_text_metrics,
    )
    from _otr_generation_budget import (  # type: ignore
        CAPACITY_PHASE_PROMPT_NO_ROOM,
        PromptContextOverflowError,
        ProviderCapacityMessages,
    )
    from _otr_scifi_p0_contract import (  # type: ignore
        MAX_QUOTE_CHARS,
        p0_source_chunks,
    )
    from _otr_scifi_news_pro_markup import (  # type: ignore
        ANNOUNCER_NAME,
        NewsProParseDefect,
        ParseDefect,
        ParsedScript,
        _HONORIFICS,
        _strip_role_parenthetical,
        build_speaker_roster,
        normalize_scifi_news_pro_markup_text,
        parse_scifi_news_pro_markup,
        render_defects,
        speaker_identity_key,
    )
    import _otr_canon as _OTRC  # type: ignore
    import _otr_episode_languages as _EPLANG  # type: ignore
    import _otr_word_delivery as _OTRWD  # type: ignore

try:
    from . import _otr_json
except ImportError:  # pragma: no cover -- flat test/standalone load
    import _otr_json  # type: ignore

try:
    from . import _otr_source_payload as _osp
except ImportError:  # pragma: no cover -- flat test/standalone load
    import _otr_source_payload as _osp  # type: ignore

# Cast pools: relative in production (package load), absolute under test.
try:
    from ..config import cast_pools as _POOLS  # type: ignore[no-redef]
except (ImportError, ValueError):
    import sys as _sys
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_REPO_ROOT))
    from config import cast_pools as _POOLS  # type: ignore[no-redef]


log = logging.getLogger("OTR")

# The LLM contract field "register" (HOW a character speaks -- doc s5) is
# load-bearing prompt vocabulary and cannot be renamed, so pydantic's
# name-shadowing warning is expected and is silenced for clean logs.
#
# Silencing it is safe only because the danger was never a call: pydantic
# reads the inherited attribute as the field's DEFAULT and could quietly make
# a required contract field optional (PBUG-20260812-02). `CastShape.register`
# is declared `Field(...)`, and that is what makes this filter safe. The suite
# pins both halves; see tests/test_writer_model_field_shadowing.py.
warnings.filterwarnings(
    "ignore", message='Field name "register"', category=UserWarning)


# ---------------------------------------------------------------------------
# Errors (doc s2: ctor (pass_id, reason, attempts))
# ---------------------------------------------------------------------------

class NewsProError(Exception):
    """Base: any fail-loud scifi_news_pro lane problem. Names the pass."""

    def __init__(self, pass_id: str, reason: str, attempts: int = 0) -> None:
        self.pass_id = pass_id
        self.reason = reason
        self.attempts = attempts
        att = f" after {attempts} attempt(s)" if attempts else ""
        super().__init__(
            f"[scifi_news_pro] pass {pass_id!r} failed{att}: {reason} "
            f"(no fallback to legacy_many_pass)"
        )


class NewsProDossierError(NewsProError):
    pass


class NewsProPitchError(NewsProError):
    pass


class NewsProTreatmentError(NewsProError):
    pass


class NewsProScriptError(NewsProError):
    pass


class NewsProParseError(NewsProError):
    pass


class NewsProCastError(NewsProError):
    pass


class NewsProAssembleError(NewsProError):
    pass



# ---------------------------------------------------------------------------
# Constants (doc s3/s8)
# ---------------------------------------------------------------------------

_TEMP = {
    "dossier": 0.30,
    "pitch": 0.90,
    "treatment": 0.40,
    "script": 0.75,
    "casting_voices": 0.40,
}


def _MARKUP_LADDER_TEMPS(t: float) -> "tuple[float, ...]":
    """The markup ladder NEVER raises temperature (2B principle). Four
    rungs (10th live smoke 2026-07-10: with the format wars won, rolls
    were dying on ONE small skeleton slip per attempt -- e.g. a missing
    closing MUSIC line -- so depth, not temperature, is the lever; the
    final rung repeats 0.30 with the defect quote)."""
    return (t, round(t * 0.66, 2), 0.30, 0.30)


_DIGEST_CHAR_CAP = 3600
_DOSSIER_WINDOW_OVERLAP_CHARS = MAX_QUOTE_CHARS - 1
_DOSSIER_FACTS_MAX = 20
_DOSSIER_NUMBERS_MAX = 20
_DOSSIER_ENTITIES_PER_BUCKET_MAX = 10

#: THE SCHEMA CEILING IS A BACKSTOP, NOT THE LIMIT.
#:
#: `_DOSSIER_ENTITIES_PER_BUCKET_MAX` is how many entities the merged dossier
#: KEEPS, and `_merge_window_dossiers` already enforces it deterministically
#: (`_balanced_window_values(limit=...)`). Putting the same number on the
#: pydantic field would make it a REFUSAL that fires first: a source naming
#: more than ten places could never be extracted at all, so the trim that
#: exists to handle exactly that case would never get to run. News stories
#: with more than ten proper nouns are ordinary, not exotic.
#:
#: Same doctrine as the score compiler's stale cue anchor ("a stale index
#: must never be a fatal count gate"): a cap that refuses a legitimate source
#: is a defect, not a safeguard. The ceiling below stays only to keep a
#: degenerate decode finite.
_DOSSIER_ENTITIES_PER_BUCKET_CEILING = 60

#: THE SAME CONTRADICTION APPLIES TO `facts_to_keep`, `allowed_numbers` and
#: `dramatizable_vectors`: a pydantic cap equal to the number `_merge_dossiers`
#: already trims them to (`_balanced_window_values(limit=...)`) would refuse a
#: source richer than the keep limit before the trim could run. These ceilings
#: are backstops too.
_DOSSIER_FACTS_CEILING = 60
_DOSSIER_NUMBERS_CEILING = 60
_DOSSIER_VECTORS_CEILING = 40
_DOSSIER_VECTORS_MAX = 10
_DIGEST_HEADLINE_CHAR_CAP = 240
_DIGEST_SOURCE_CHAR_CAP = 120
_DIGEST_DATE_CHAR_CAP = 64
_DIGEST_SUMMARY_CHAR_CAP = 720
_DIGEST_FRAME_TRIM_MARK = " [...TRIMMED]"

# The finite P0 source dossier may retain a source-proof reservation. Every
# prose-bearing pass below uses the provider's remaining output capacity.
_MAX_NEW_TOKENS = {"dossier": 700}

_SCHEMA_VERSION = "scifi_news_pro_v1"

_DECK_PATH = (
    Path(__file__).resolve().parent / "story_packs" / "scifi_news_pro"
    / "frame_deck.json"
)


# ---------------------------------------------------------------------------
# Artifact models (doc s5; pydantic v2)
# ---------------------------------------------------------------------------

class NamedEntities(BaseModel):
    """Extraction metadata. The per-bucket LIMIT is applied by the merge, not
    by this schema -- see `_DOSSIER_ENTITIES_PER_BUCKET_CEILING`."""

    people: list[str] = Field(
        default_factory=list,
        max_length=_DOSSIER_ENTITIES_PER_BUCKET_CEILING,
    )
    places: list[str] = Field(
        default_factory=list,
        max_length=_DOSSIER_ENTITIES_PER_BUCKET_CEILING,
    )
    things: list[str] = Field(
        default_factory=list,
        max_length=_DOSSIER_ENTITIES_PER_BUCKET_CEILING,
    )


class DossierLLM(BaseModel):
    """Source-grounding artifact; prose length is never judged."""

    facts_to_keep: list[str] = Field(
        min_length=1,
        max_length=_DOSSIER_FACTS_CEILING,
    )
    allowed_numbers: list[str] = Field(
        default_factory=list,
        max_length=_DOSSIER_NUMBERS_CEILING,
    )
    named_entities: NamedEntities
    dramatizable_vectors: list[str] = Field(
        default_factory=list,
        max_length=_DOSSIER_VECTORS_CEILING,
    )

    @field_validator("facts_to_keep")
    @classmethod
    def _facts_must_be_nonblank(cls, values):
        if any(not str(value).strip() for value in values):
            raise ValueError("facts_to_keep entries must be nonblank")
        return values


class Pitch(BaseModel):
    frame_card: str
    logline: str
    hook: str
    scifi_device: str
    cast_size: int = Field(ge=1, le=8)
    ending_shape: Literal[
        "paid_victory", "quiet_loss", "ironic_turn", "open_question"
    ]


#: The ONLY real ceiling on speaking characters: one per distinct voice.
#:
#: OPERATOR DIRECTIVE 2026-08-12, ALL BANKS: *"remove the cap, the story can
#: have as many characters as it wants."* So `num_characters` is now a REQUEST,
#: not a gate -- exactly like `target_words` (see the no-word-count-chasing
#: rule). Nothing refuses a story for wanting a third voice.
#:
#: What survives is PHYSICAL, not policy. `_make_casting_validator` enforces
#: *"two characters never share a voice"*, and `_deal_voice_menu` refuses when
#: stock is short, so the cast cannot exceed the voice pool without either
#: giving two characters one voice (a correctness defect the operator calls out
#: by name) or failing at casting AFTER the whole script is written. Gating here
#: fails closed EARLY and says why.
#:
#: Kept as a constant rather than read from the pool at import time, because
#: pydantic needs a literal when the class is built and an import-order
#: dependency here would be worse than a number with a test on it.
#: `tests/test_cast_size_is_a_request.py` asserts this equals the live stock, so
#: a pool that grows or shrinks reports the drift instead of hiding it.
MAX_SPEAKING_CAST = 10


_HALF_CAPITALS = re.compile(r"\b[A-Z]{3,}[a-z]+\b")


def _one_case(name: str) -> str:
    """``DR. ELARA VASquez`` -> ``DR. ELARA VASQUEZ``. Qwen4 sometimes drops out of
    capitals in mid-word, and this name is what the captions and credits print
    (live, 2026-12-31)."""
    capitals = _HALF_CAPITALS.sub("", name).isupper()
    return _HALF_CAPITALS.sub(
        lambda word: word[0].upper() if capitals else word[0].capitalize(), name)


class CastShape(BaseModel):
    """Canonical structural cast-name source."""

    name: str
    role: str
    want: str
    pressure: str
    #: `Field(...)` is not decoration -- it is the whole fix for
    #: PBUG-20260812-02, and REMOVING it silently re-breaks the writer.
    #: `register` also names a method reachable on BaseModel (pydantic's
    #: ModelMetaclass inherits ABCMeta), so a bare `register: str` does NOT
    #: declare a required field: pydantic reads the inherited attribute as the
    #: field's DEFAULT. The field then goes OPTIONAL, the JSON schema handed to
    #: the writer stops requiring it, and any cast shape that omits it carries a
    #: bound method -- which reaches the prompt as "<bound method ...>" and kills
    #: the node on the next json.dumps. `Field(...)` shadows the inherited
    #: attribute and restores the declared intent: required, no default.
    register: str = Field(...)

    @field_validator("name")
    @classmethod
    def _legal_speaker_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("cast name must not be blank")
        if value.strip().casefold() == ANNOUNCER_NAME.casefold():
            raise ValueError("cast name must never collide with ANNOUNCER")
        return _one_case(value.strip())


class Treatment(BaseModel):
    title: str
    dramatic_question: str
    setting: str
    cast_shapes: list[CastShape] = Field(min_length=1,
                                         max_length=MAX_SPEAKING_CAST)
    turn: str
    priced_ending: dict[str, str]
    news_thread: str
    news_close_read: str = ""

    @model_validator(mode="after")
    def _structural_contract(self) -> "Treatment":
        names = [shape.name for shape in self.cast_shapes]
        identity_keys = [" ".join(name.split()).casefold() for name in names]
        if len(set(identity_keys)) != len(identity_keys):
            raise ValueError(
                "cast names must be unique under case-insensitive identity, "
                f"got {names}"
            )
        for key in ("choice", "cost_paid"):
            if not str(self.priced_ending.get(key) or "").strip():
                raise ValueError(f"priced_ending.{key} is required")
        return self


class CastVoice(BaseModel):
    name: str
    role: str
    # THE CHARACTER IN THREE FIELDS (2026-10-18), the split every source bank
    # writes. `appearance` is only what the portrait artist sees; `presence`
    # is body and behaviour, asked for here; the row's `voice_cue` comes from
    # `register`, which this pass already writes. `presence` was first mapped
    # from the treatment's `pressure`, but that is plot ("the skepticism of
    # the townspeople") and reached the video prompts as a look (live leg,
    # 2026-10-18).
    appearance: str
    presence: str = ""

    @field_validator("presence", mode="before")
    @classmethod
    def _presence_null_is_empty(cls, value):
        return "" if value is None else value
    gender: Literal["male", "female"]
    age_band: Literal["20s", "30s", "40s", "50s", "60s", "n/a"] = "n/a"

    @field_validator("gender", mode="before")
    @classmethod
    def _canonicalize_gender_synonyms(cls, value):
        """RUNG 1 of two: fix the spellings, guess nothing.

        `woman` is not `female` to a Literal, and a model that writes `Male`
        or `M` has answered the question correctly in a spelling this schema
        refuses. Those are transport, not decisions, so they are canonicalized
        here -- exactly as `age_band` above already normalizes its own junk.

        THE AUTHORITY IS IMPORTED, NOT RE-TYPED. `canonical_bank_gender` is
        the voice bank's synonym map and it PASSES THROUGH anything it does
        not recognise, lower-cased. That pass-through is the point: a genuine
        HEDGE (`both`, `n/a`, `nonbinary`) is NOT a spelling problem and must
        NOT be silently resolved to a coin-flip here -- it still fails the
        Literal and falls to rung 2, which reads the answer off the voice the
        model actually picked. A fourth private copy of the male/female
        vocabulary is precisely the defect class fixed elsewhere today.
        """
        if value is None:
            return value
        try:
            from ._otr_roster_gender import canonical_bank_gender
        except ImportError:  # pragma: no cover -- flat/standalone load
            from _otr_roster_gender import canonical_bank_gender  # type: ignore
        return canonical_bank_gender(value)

    @field_validator("age_band", mode="before")
    @classmethod
    def _normalize_ageless(cls, value):
        if value is None:
            return "n/a"
        text = str(value).strip().lower().replace("\\", "/")
        if text in {"", "n/a", "na", "none", "null", "unknown", "n.a.", "-"}:
            return "n/a"
        return text

    register: str = ""
    timbre: str
    want: str = ""
    pressure: str = ""


class NewsCloseRead(BaseModel):
    """P2c: the 1-3 sentence factual close (read-split, S1b). Floor 40,
    not the doc's 80 -- the 27th live smoke killed a perfectly factual
    78-char read; brevity is a style preference, never a correctness
    gate.

    This Field has no `max_length` on purpose (brevity is not a correctness
    gate): the bound lives in the `scifi_news_pro_news_read_system` seam
    text the model actually reads."""

    news_close_read: str = Field(min_length=1)


class CastingVoices(BaseModel):
    cast: list[CastVoice] = Field(min_length=1, max_length=MAX_SPEAKING_CAST)

    @model_validator(mode="before")
    @classmethod
    def _accept_unwrapped(cls, data):
        """Wrapper tolerance (18th live smoke 2026-07-10): a truncated
        or envelope-dropping response can arrive as a BARE list of cast
        entries or a single entry dict -- wrap it so the SPEAKER-SET
        equality gate (which teaches) judges it instead of a raw schema
        error the repair cannot act on."""
        if isinstance(data, list):
            return {"cast": data}
        if isinstance(data, dict) and "cast" not in data and "name" in data:
            return {"cast": [data]}
        return data


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _norm_ws(text: str) -> str:
    """Whitespace-collapsed form for verbatim proof matching (exact words,
    exact order; ignores how a phrase wrapped)."""
    return " ".join(str(text).split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seam(pack: Any, name: str) -> str:
    """Direct prompt_stages read (original_radio accessor pattern)."""
    stages = getattr(pack, "prompt_stages", None) or {}
    value = str(stages.get(name) or "")
    if not value.strip():
        raise NewsProError(
            "seam",
            f"pack seam {name!r} missing/empty (pack "
            f"{getattr(pack, 'story_model_id', '?')!r}); author it in the "
            f"pack -- the accessors reject declared-but-empty seams",
        )
    return value


def _helper_ctx(slot_scheduler: Any, name: str):
    """slot_scheduler.helper_context attribution when available; inert
    under unit tests that pass slot_scheduler=None."""
    if slot_scheduler is None:
        return nullcontext()
    return slot_scheduler.helper_context(name)


def _creative_context_cap_fn(slot_scheduler: Any):
    """Return a zero-arg resolver for the creative slot's real context window.

    ``None`` when the scheduler cannot report one -- a test double, or a
    scheduler older than `context_cap_for` -- and the ladder then keeps its
    flat estimate. Shaped like `_helper_ctx` above for the same reason: the
    runner is handed a scheduler whose shape it must not assume.
    """
    reader = getattr(slot_scheduler, "context_cap_for", None)
    if not callable(reader):
        return None
    return lambda: reader("creative")


def _counting(slot_fn: Callable[..., str], box: dict | None = None):
    """Runner-local counting wrapper (media-interpreter precedent, r2/S2):
    structured_call does not return attempt counts on success, so the
    receipt reads the wrapper's counter.

    The slot's schema-binding hook is forwarded by re-wrapping, so a pass that
    binds through this wrapper is constrained AND still counted in the same
    ``box`` (``forward_schema_binding``)."""
    box = {"calls": 0} if box is None else box

    def _fn(msgs, *, temperature, max_new_tokens):
        box["calls"] += 1
        return slot_fn(
            msgs, temperature=temperature, max_new_tokens=max_new_tokens)

    forward_schema_binding(_fn, slot_fn, lambda bound: _counting(bound, box)[0])
    return _fn, box


def _ledger_meta(led: Any) -> dict:
    """Return the live meta mapping after any Ledger.save() rebind."""
    return led.data.setdefault("meta", {})


def _news_pro_meta(led: Any) -> dict:
    """Return the live NewsPro mapping; never retain it across save()."""
    return _ledger_meta(led).setdefault("scifi_news_pro", {})


def _stamp_cast_contract(led: Any, *, resolved: Mapping[str, Any],
                         source_bank_row: Any, decision=None) -> dict:
    """Stamp ``meta.cast_contract`` -- the cameo DECISION this lane never made.

    This lane derives its cast from the script the model already wrote
    (``_speakers_in_order`` -> ``_assign_voices``), so it never reaches
    ``lock_cast()`` and, until now, never stamped this key: every episode
    shipped ``cast_contract: {}`` (PBUG-20260811-03, confirmed on
    ``signal_lost_blood_red_water_20260815_195226``). Nothing failed and
    nothing logged, and a reader could not tell a declined cameo from one that
    was never considered.

    Called AFTER ``_assemble``, which saves incrementally -- ``Ledger.save()``
    rebinds ``led.data``, so the live meta is reacquired here rather than
    written through the caller's stale mapping. ``require_ledger_save`` further
    down persists it.

    No render-path behaviour changes: no cameo is cast, and the contract
    carries no ``cast_seed``, so CastLock's replay branch stays untaken and
    credits keep falling back to ``meta.episode_seed``.
    """
    from . import _otr_casting as _OTRCAST

    contract = _OTRCAST.content_owned_cast_contract(
        source_bank_id=str(
            getattr(source_bank_row, "source_bank_id", "") or ""
        ),
        num_characters_request=int(resolved.get("num_characters") or 0),
        num_characters_locked=_OTRCAST.count_locked_characters(
            led.data.get("cast") or []
        ),
        # THE SAME decision the roll receipt carries. Passing it here is what
        # makes the contract and the receipt incapable of disagreeing about
        # whether Lemmy is in the show.
        decision=decision,
    )
    _ledger_meta(led)["cast_contract"] = contract
    log.info(
        "[scifi_news_pro] cast contract stamped: lemmy_hit=%s policy=%s "
        "characters requested=%d locked=%d",
        contract["lemmy_hit"], contract["lemmy_policy"],
        contract["num_characters_request"],
        contract["num_characters_locked"],
    )
    return contract


def _resolve_seed() -> int:
    """OTR_SCIFI_NEWS_PRO_SEED reproduces the frame-card/stance deal AND the
    announcer voice draw (r3/S2); OS entropy otherwise. The resolved
    value is stamped in meta.scifi_news_pro.seed either way."""
    raw = otr_env.get("OTR_SCIFI_NEWS_PRO_SEED", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            raise NewsProError(
                "deal", f"OTR_SCIFI_NEWS_PRO_SEED must be an int, got {raw!r}")
    return random.SystemRandom().randrange(2 ** 63)


def _word_re(term: str) -> "re.Pattern[str]":
    return re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)


#: A letter, digit or underscore that would continue a word in a script
#: written with spaces: anything `\w` matches except Han (the extensions
#: beyond the Basic Multilingual Plane included), kana (with its phonetic
#: extensions and supplements), and the marks written among them (々 〆 〇).
_SPACED_WORD_CHAR = (r"[^\W\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf"
                     r"\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U0001b000-\U0001b16f"
                     r"\U00020000-\U0003ffff]")


_SPACED_WORD_CHAR_RE = re.compile(_SPACED_WORD_CHAR)


def _continues_spaced_word(ch: str) -> bool:
    """Would ``ch`` continue a word of a spaced script? A letter or digit of
    one (``_SPACED_WORD_CHAR``), or a combining mark: a Devanagari vowel sign
    is a mark, not a letter, so without this "एमआईटी" (MIT) matched inside
    "प्रीएमआईटी" across the sign that joins the prefix (Composer QA of
    c3dbaa6c)."""
    return bool(ch) and (bool(_SPACED_WORD_CHAR_RE.match(ch))
                         or unicodedata.category(ch) in ("Mn", "Mc"))


class _AnchorPattern:
    """``term`` as a whole word, for the closing read's source check in any of
    the episode languages (PBUG-20260929-06). ``search`` returns the first
    occurrence that stands on its own, or None, like a compiled pattern's.

    `\\b` counts Han and kana as word characters, and Japanese and Chinese
    write no spaces, so a close that named its source as "MITの研究" or
    "于2026年发表" was refused for naming nothing. Here only a letter, digit or
    combining mark of a spaced script continues the term -- "Adamの" is still
    not "Ada" -- and a term that ends in a full stop ("U.S.") matches before a
    space, which `\\b` refused as well."""

    def __init__(self, term: str):
        self._re = re.compile(re.escape(term), re.IGNORECASE)

    def search(self, text: str):
        for found in self._re.finditer(text):
            before = text[found.start() - 1] if found.start() > 0 else ""
            after = text[found.end()] if found.end() < len(text) else ""
            if not _continues_spaced_word(before) and not _continues_spaced_word(after):
                return found
        return None


def _anchor_re(term: str) -> _AnchorPattern:
    return _AnchorPattern(term)


def _folded_for_matching(text: str) -> str:
    """``text`` as the source check compares it: compatibility forms folded
    (NFKC -- full-width letters and digits become ASCII) and every other
    decimal digit written as its ASCII digit, since a Hindi close may write
    the year 2026 as २०२६."""
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        value = unicodedata.decimal(ch, None)
        out.append(str(value) if value is not None and not ch.isascii() else ch)
    return "".join(out)


# Spelled-number equivalence (16th live smoke 2026-07-10: the story said
# "seven days" / "Eighth day"; the dossier correctly extracted 7 and 8 as
# digits and the verbatim gate killed a faithful extraction).
_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen",
         "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen")
_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
         60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
_ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth",
             "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
             "twelfth", "thirteenth", "fourteenth", "fifteenth",
             "sixteenth", "seventeenth", "eighteenth", "nineteenth")


def _spelled_forms(tok: str) -> "tuple[str, ...]":
    """Cardinal + ordinal word forms for a small integer token (0-100),
    hyphen and space compound variants included; () for anything else."""
    if not tok.isdigit():
        return ()
    n = int(tok)
    if n > 100:
        return ()
    forms: "list[str]" = []
    if n < 20:
        forms.append(_ONES[n])
        forms.append(_ORDINALS[n])
    elif n == 100:
        forms += ["hundred", "one hundred", "hundredth"]
    else:
        tens, ones = (n // 10) * 10, n % 10
        base = _TENS[tens]
        if ones == 0:
            forms += [base, base.rstrip("y") + "ieth"]
        else:
            forms += [f"{base}-{_ONES[ones]}", f"{base} {_ONES[ones]}",
                      f"{base}-{_ORDINALS[ones]}",
                      f"{base} {_ORDINALS[ones]}"]
    return tuple(forms)


# ---------------------------------------------------------------------------
# Frame deck + deal (doc s9/s13; entropy data, JSON owns content)
# ---------------------------------------------------------------------------

def _load_frame_deck(path: "Path | None" = None) -> dict:
    p = Path(path) if path is not None else _DECK_PATH
    try:
        deck = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NewsProPitchError(
            "pitch", f"frame deck unreadable at {p}: {exc}") from exc
    if deck.get("schema_version") != "scifi_news_pro_deck_v1":
        raise NewsProPitchError(
            "pitch",
            f"frame deck schema_version "
            f"{deck.get('schema_version')!r} != 'scifi_news_pro_deck_v1'")
    cards = deck.get("cards") or []
    stances = deck.get("stances") or []
    names = [c.get("name") for c in cards]
    if len(cards) < 3 or len(set(names)) != len(names):
        raise NewsProPitchError(
            "pitch",
            f"frame deck needs >= 3 uniquely-named cards, got {len(cards)}")
    if not stances:
        raise NewsProPitchError("pitch", "frame deck has no stances")
    return deck


def _deal(rng: random.Random, deck: dict):
    """Deal one frame card and one stance for every requested length."""
    return (
        (rng.choice(list(deck["cards"])),),
        rng.choice(list(deck["stances"])),
    )


# ---------------------------------------------------------------------------
# Scene envelope (python computes BEFORE any LLM call; doc s3/s13)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SceneEnvelope:
    """Advisory scene plan derived before generation; never a delivery gate.

    The scene count follows the ACT TOPOLOGY, like every other lane.
    """

    scene_count: int

    def __post_init__(self) -> None:
        if type(self.scene_count) is not int or self.scene_count < 1:
            raise TypeError("scene_count must be a positive strict int")


def _build_envelope(act_count: int) -> SceneEnvelope:
    """Advisory scene count for this act count. Never a delivery gate."""
    acts = int(act_count)
    if not (_OTRB.MIN_ACT_COUNT <= acts <= _OTRB.MAX_ACT_COUNT):
        raise NewsProScriptError(
            "script",
            f"act_count must be {_OTRB.MIN_ACT_COUNT}..{_OTRB.MAX_ACT_COUNT}, "
            f"got {acts}",
        )
    return SceneEnvelope(scene_count=acts)


def _validate_scene_envelope(envelope: Any) -> None:
    if type(envelope) is not SceneEnvelope:
        raise NewsProScriptError(
            "final_draft",
            "envelope must be an exact SceneEnvelope artifact",
        )
    if envelope != _build_envelope(envelope.scene_count):
        raise NewsProScriptError(
            "final_draft",
            "envelope does not match its advisory scene plan",
        )


@dataclass(frozen=True)
class PassAttemptTrace:
    """One observed P3/P5 markup call; never an inferred attempt count."""

    attempt: int
    temperature: float
    outcome: Literal["parse_rejected", "accepted"]
    output_budget_mode: Literal["provider_capacity"] = "provider_capacity"
    selected: bool = False
    parse_defects: "tuple[str, ...]" = ()
    character_words: "int | None" = None
    scene_character_words: "tuple[int, ...]" = ()

    def __post_init__(self) -> None:
        valid_outcomes = {"parse_rejected", "accepted"}
        if type(self.attempt) is not int:
            raise TypeError("attempt must be a strict int")
        if self.attempt < 1:
            raise ValueError("attempt must be positive")
        if (isinstance(self.temperature, bool)
                or not isinstance(self.temperature, (int, float))
                or not math.isfinite(float(self.temperature))):
            raise TypeError("temperature must be one finite number")
        if self.outcome not in valid_outcomes:
            raise ValueError(
                f"outcome must be one of {sorted(valid_outcomes)}, got "
                f"{self.outcome!r}")
        if self.output_budget_mode != "provider_capacity":
            raise ValueError("output_budget_mode must be provider_capacity")
        if type(self.selected) is not bool:
            raise TypeError("selected must be a strict boolean")
        if (not isinstance(self.parse_defects, tuple)
                or any(not isinstance(value, str)
                       for value in self.parse_defects)):
            raise TypeError("parse_defects must be an immutable string tuple")
        if (self.character_words is not None
                and (type(self.character_words) is not int
                     or self.character_words < 0)):
            raise TypeError("character_words must be a non-negative strict int")
        if (not isinstance(self.scene_character_words, tuple)
                or any(type(value) is not int or value < 0
                       for value in self.scene_character_words)):
            raise TypeError(
                "scene_character_words must be an immutable tuple of "
                "non-negative strict ints")
        if self.selected != (self.outcome == "accepted"):
            raise ValueError("selected must be true exactly for an accepted attempt")


@dataclass(frozen=True)
class ConstituentProof:
    text: str
    artifact: str
    span: "tuple[int, int]"


@dataclass(frozen=True)
class ProofMapEntry:
    line_id: str
    constituents: "tuple[ConstituentProof, ...]"


@dataclass(frozen=True)
class FinalDraftHashes:
    raw_sha256: str
    normalized_sha256: str
    parsed_sha256: str
    proof_map_sha256: str
    artifact_sha256: str


@dataclass(frozen=True)
class FinalDraft:
    """The first structurally clean, safety-cleaned script authority."""

    raw_source: str
    normalized_source: str
    parsed: ParsedScript
    proof_map: "tuple[ProofMapEntry, ...]"
    p3_attempts: "tuple[PassAttemptTrace, ...]"
    hashes: FinalDraftHashes
    #: Whether this draft reached acceptance through the ladder's salvage
    #: rung. IT MUST TRAVEL WITH THE DRAFT: the seal checks below re-parse the
    #: raw source and compare, and a re-parse under DIFFERENT rules is not a
    #: seal of the same artifact -- it would re-reject exactly the rows
    #: salvage admitted and report a stale seal for a draft nothing changed.
    salvaged: bool = False
    #: The alias map the parse was performed against, for the same reason.
    speaker_aliases: "tuple[tuple[str, tuple[str, ...]], ...]" = ()
    #: The locked roster the parse was performed against -- the treatment's
    #: cast, silent members included -- for the same reason again, and the one
    #: that cost finished episodes (plan item 5, 2026-10-14). The seal check
    #: used to rebuild a roster from the speakers in the OUTPUT: that promoted
    #: adopted strangers to locked cast and dropped silent originals, so a
    #: salvaged script that nothing had touched re-parsed differently and was
    #: thrown away as "parsed artifact seal is stale". Defaults to empty only
    #: so the dataclass can be built; validation refuses a draft without one.
    #: Bound into the artifact seal.
    cast_roster: "tuple[str, ...]" = ()

    def alias_map(self) -> "dict[str, list[str]]":
        return {name: list(values) for name, values in self.speaker_aliases}


# ---------------------------------------------------------------------------
# Voice menu (doc s9: stable ids; python owns the larynx)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VoiceMenuEntry:
    menu_id: str
    gender: str
    description: str
    preset: str          # python-side only; never shown to the LLM


@dataclass(frozen=True)
class VoiceMenu:
    entries: "tuple[VoiceMenuEntry, ...]"

    def by_id(self) -> "dict[str, VoiceMenuEntry]":
        return {e.menu_id: e for e in self.entries}

    def prompt_lines(self) -> str:
        return "\n".join(
            f"- {e.menu_id} ({e.gender}): {e.description}"
            for e in self.entries
        )


def _deal_voice_menu(cast_size: int, taken: "set[str] | None" = None) -> VoiceMenu:
    """Menu derived at runtime from config/cast_pools (r1/S3 + r2/S4):
    the menu only ever offers what exists. Entries carry STABLE IDS
    (descriptions are not guaranteed unique); P6 orders BY menu_id and
    python validates BY menu_id. Preflight (r4/S1 stage 1): total usable
    capacity >= cast_size BEFORE P6 (gender is P6's choice, so
    gender-compatibility cannot be pre-checked).

    ``taken`` withholds presets already spoken for. On a cameo episode that is
    LEMMY's fixed preset: it lives in the OPEN pool -- its timbre row literally
    reads gravelly/engineer/mechanic, which is exactly what a casting LLM
    reaches for -- so without withholding it the menu would offer his larynx to
    another character and two people would share a voice.
    """
    gender_by_preset = {
        p: g for p, g, _lang, _tags in _POOLS.VOICE_PROFILES
    }
    pool = _POOLS.open_voice_pool(set(taken or ()))
    entries = tuple(
        VoiceMenuEntry(
            menu_id=f"m{i + 1:02d}",
            gender=gender_by_preset.get(preset, "male"),
            description=short,
            preset=preset,
        )
        for i, (preset, short) in enumerate(pool)
    )
    if len(entries) < int(cast_size):
        raise NewsProCastError(
            "casting_voices",
            f"voice stock capacity {len(entries)} < cast size {cast_size} "
            f"(preflight, before any P6 LLM call)")
    return VoiceMenu(entries)


# ---------------------------------------------------------------------------
# post_validator factories (r2/S1: runtime-state checks live here, not in
# model validators)
# ---------------------------------------------------------------------------

def _entity_in_source(ent: str, hay: str, hay_words: "set[str]") -> bool:
    for tok in _norm_ws(ent).replace("’", "'").split():
        tok = tok.strip(".,;:!?'\"()").casefold()
        if tok.endswith("'s"):
            tok = tok[:-2]
        if len(tok) <= 2:
            continue
        if _word_re(tok).search(hay):
            continue
        # Demonym/inflection tolerance (24th live smoke: 'Scottish' vs
        # 'Scotland'): a shared prefix of >= 4 chars with any source
        # word is the same referent.
        if any(len(tok) >= 4 and w[:4] == tok[:4]
               for w in hay_words if len(w) >= 4):
            continue
        return False
    return True


def _filter_dossier_entities(dossier: DossierLLM,
                             digest: str) -> "tuple[DossierLLM, list[str]]":
    """Delete-only entity filtering (python judges): entities the source
    text cannot corroborate are DROPPED from the extraction and reported
    -- never retried (world-knowledge expansions like CMU -> Carnegie
    Mellon are unbounded) and never allowed to widen the READ gate's
    legality corpus."""
    hay = _norm_ws(digest).casefold().replace("’", "'")
    hay_words = {w.strip(".,;:!?'\"()") for w in hay.split()}
    dropped: "list[str]" = []
    kept: "dict[str, list[str]]" = {}
    for field_name in ("people", "places", "things"):
        vals = getattr(dossier.named_entities, field_name)
        kept[field_name] = []
        for ent in vals:
            if _entity_in_source(ent, hay, hay_words):
                kept[field_name].append(ent)
            else:
                dropped.append(ent)
    # Numbers too (30th live smoke): an allowed number the source text
    # cannot corroborate (verbatim or spelled) is dropped -- shrinking
    # the read's numeral legality, never widening it.
    kept_numbers: "list[str]" = []
    for num in dossier.allowed_numbers:
        norm = _norm_ws(num).casefold().replace("’", "'")
        if norm in hay or any(
                _word_re(f).search(hay)
                for f in _spelled_forms(norm.rstrip(".,"))):
            kept_numbers.append(num)
        else:
            dropped.append(num)
    if not dropped:
        return dossier, []
    return dossier.model_copy(update={
        "named_entities": NamedEntities(**kept),
        "allowed_numbers": kept_numbers}), dropped


def _make_pitch_validator(cards, n_max: int):
    """Restore the dealt card identity, and gate on the REAL ceiling only.

    ``n_max`` is the operator's REQUESTED cast size and is deliberately NOT
    enforced (operator directive 2026-08-12, all banks: *"remove the cap, the
    story can have as many characters as it wants"*). It survives as the number
    the prompt ASKS for; see :data:`MAX_SPEAKING_CAST` for what actually binds.
    """
    del n_max
    card_name = cards[0]["name"]

    def _check(pitch: Pitch) -> "str | None":
        pitch.frame_card = card_name
        if pitch.cast_size > MAX_SPEAKING_CAST:
            return (f"pitch cast_size {pitch.cast_size} > {MAX_SPEAKING_CAST}, "
                    f"the number of distinct voices in stock")
        return None

    return _check


def _make_treatment_validator(
    dossier: DossierLLM,
    n_max: int,
    provenance: "dict[str, str]",
    digest: str = "",
    decision=None,
):
    """Gate the cast on the REAL ceiling -- the voice stock, not the request --
    and on the cameo DECISION, which was made before any authoring.

    The cameo checks are presence/count ONLY, never prose: a retry burned on
    cosmetic drift is a retry not spent on the actual defect. On a hit the
    treatment must name LEMMY exactly once AND leave room for somebody else --
    a cast of Lemmy alone is a different show, not a cameo. On a miss the name
    is RESERVED show-wide on this lane, because an accidental second Lemmy would
    be dealt a random voice from the open pool and arrive as a stranger wearing
    his name.
    """
    del dossier, provenance, digest, n_max

    def _check(model: Treatment) -> "str | None":
        if len(model.cast_shapes) > MAX_SPEAKING_CAST:
            return (f"cast_shapes {len(model.cast_shapes)} > "
                    f"{MAX_SPEAKING_CAST}, the number of distinct voices in "
                    f"stock")

        lemmy_shapes = [s for s in model.cast_shapes if _is_lemmy(s.name)]
        if decision is not None and decision.lemmy_hit:
            if len(lemmy_shapes) != 1:
                return (f"the cameo is IN this episode, so the cast must name "
                        f"{LEMMY_NAME} exactly once; found {len(lemmy_shapes)}")
            if len(model.cast_shapes) < 2:
                return (f"{LEMMY_NAME} is a cameo, so the cast needs at least "
                        f"one other character alongside him")
        elif lemmy_shapes:
            return (f"{LEMMY_NAME} is not in this episode and the name is "
                    f"reserved; remove that cast shape")
        return None

    return _check


def _normalize_lemmy_shape(treatment: "Treatment", decision) -> "Treatment":
    """Pin the cameo's IDENTITY on an accepted treatment; leave his STAKE alone.

    Rewrites exactly two fields on the model's LEMMY shape:

    * ``name`` -- so the spelling is the show's, not this episode's.
    * ``register`` -- from ``LEMMY_PROFILE["speech_signature"]``. This is how
      the Cockney reaches written dialogue at all: the script prompt consumes
      ``shape.register`` verbatim, and the profile has no ``register`` key of
      its own, so the signature is what belongs there.

    ``want`` / ``pressure`` / ``role`` are the model's and stay untouched. The
    stake is what makes him belong to THIS story; a Python-canned one is the
    stapled-on cameo the six-line exemplar bar exists to reject.
    """
    if decision is None or not decision.lemmy_hit:
        return treatment

    shapes = []
    rewritten = False
    for shape in treatment.cast_shapes:
        if _is_lemmy(shape.name):
            shapes.append(shape.model_copy(update={
                "name": LEMMY_NAME,
                "register": _POOLS.LEMMY_PROFILE["speech_signature"],
            }))
            rewritten = True
        else:
            shapes.append(shape)

    if not rewritten:
        return treatment
    return treatment.model_copy(update={"cast_shapes": shapes})


def _make_casting_validator(menu: VoiceMenu, speakers: "list[str]"):
    """Speaker-set equality + menu-id legality + gender/timbre feasibility
    (validated after the script seal; malformed casting data alone retries)."""
    by_id = menu.by_id()
    want = set(speakers)

    def _check(m: CastingVoices) -> "str | None":
        # The speaker set is LOCKED and Python owns it: these are the names in
        # the sealed script. A name the model re-typed with different case or
        # spacing is a copy of our own string, not a casting decision -- restore
        # it. A genuinely different name is a real defect and still goes back.
        by_normal = {_norm_ws(name).casefold(): name for name in speakers}
        for row in m.cast:
            canonical = by_normal.get(_norm_ws(row.name).casefold())
            if canonical is not None and row.name != canonical:
                row.name = canonical
        got = [c.name for c in m.cast]
        if len(set(got)) != len(got):
            return f"duplicate cast names {got}"
        if set(got) != want:
            return (f"cast names {sorted(got)} != script speakers "
                    f"{sorted(want)} -- cast EXACTLY the script's speakers")
        taken: set[str] = set()
        for c in m.cast:
            entry = by_id.get(c.timbre)
            if entry is None:
                return (f"{c.name}: timbre {c.timbre!r} is not a menu id "
                        f"(pick from the AVAILABLE VOICE STOCK)")
            if entry.gender != c.gender:
                legal = [e.menu_id for e in menu.entries
                         if e.gender == c.gender]
                return (f"{c.name}: menu id {c.timbre} is {entry.gender}, "
                        f"but gender is {c.gender!r} -- pick one of the "
                        f"{c.gender} ids instead: {', '.join(legal)}")
            if c.timbre in taken:
                return (f"{c.name}: timbre {c.timbre} already taken -- "
                        f"two characters never share a voice")
            taken.add(c.timbre)
        return None

    return _check


# ---------------------------------------------------------------------------
# LLM passes (doc s3/s8/s10)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _DossierWindow:
    index: int
    body_start: int
    body_end: int
    digest: str


def _raw_digest_header(payload: "Mapping[str, Any]") -> str:
    return (
        f"HEADLINE: {payload.get('headline', '')}\n"
        f"SOURCE: {payload.get('source', '')} {payload.get('date', '')}\n"
        f"SUMMARY: {payload.get('summary', '')}\n\n"
    )


def _bounded_frame_value(value: Any, *, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    keep = limit - len(_DIGEST_FRAME_TRIM_MARK)
    return text[:keep].rstrip() + _DIGEST_FRAME_TRIM_MARK


def _digest_header(payload: "Mapping[str, Any]") -> str:
    """Bound repeated framing while leaving the selected body untouched."""
    raw = _raw_digest_header(payload)
    body = str(payload.get("full_text") or payload.get("seed_text") or "")
    if len(raw) + len(body) <= _DIGEST_CHAR_CAP:
        return raw
    return (
        "HEADLINE: "
        + _bounded_frame_value(
            payload.get("headline"),
            limit=_DIGEST_HEADLINE_CHAR_CAP,
        )
        + "\nSOURCE: "
        + _bounded_frame_value(
            payload.get("source"),
            limit=_DIGEST_SOURCE_CHAR_CAP,
        )
        + " "
        + _bounded_frame_value(
            payload.get("date"),
            limit=_DIGEST_DATE_CHAR_CAP,
        )
        + "\nSUMMARY: "
        + _bounded_frame_value(
            payload.get("summary"),
            limit=_DIGEST_SUMMARY_CHAR_CAP,
        )
        + "\n\n"
    )


def _source_body(payload: "Mapping[str, Any]") -> "tuple[str, str]":
    full_text = str(payload.get("full_text") or "")
    if full_text:
        return "full_text", full_text
    return "seed_text", str(payload.get("seed_text") or "")


def _build_source_preview(payload: "Mapping[str, Any]") -> str:
    """Bounded raw-text preview; the merged dossier owns full coverage."""
    _route, body = _source_body(payload)
    return (_digest_header(payload) + body)[:_DIGEST_CHAR_CAP]


def _validate_dossier_windows(
    payload: "Mapping[str, Any]",
    windows: "Sequence[_DossierWindow]",
    *,
    overlap_chars: int,
) -> None:
    """Prove that a proposed window set covers the selected body exactly."""
    if not windows:
        raise NewsProDossierError(
            "dossier", "complete-source window set is empty")
    header = _digest_header(payload)
    _route, body = _source_body(payload)
    covered_end = 0
    previous: "_DossierWindow | None" = None
    for expected_index, window in enumerate(windows):
        if window.index != expected_index:
            raise NewsProDossierError(
                "dossier",
                "complete-source windows have non-sequential indices",
            )
        if (
            window.body_start < 0
            or window.body_end < window.body_start
            or window.body_end > len(body)
        ):
            raise NewsProDossierError(
                "dossier",
                f"source window {window.index} has invalid body coordinates",
            )
        if expected_index == 0 and window.body_start != 0:
            raise NewsProDossierError(
                "dossier", "complete-source coverage does not start at zero")
        if previous is not None:
            if window.body_start > covered_end:
                raise NewsProDossierError(
                    "dossier",
                    f"source window {window.index} leaves a coverage gap",
                )
            if previous.body_end - window.body_start != overlap_chars:
                raise NewsProDossierError(
                    "dossier",
                    f"source window {window.index} overlap drifted from "
                    f"{overlap_chars} characters",
                )
        if body and window.body_end <= covered_end:
            raise NewsProDossierError(
                "dossier",
                f"source window {window.index} does not advance coverage",
            )
        expected_digest = header + body[window.body_start:window.body_end]
        if window.digest != expected_digest:
            raise NewsProDossierError(
                "dossier",
                f"source window {window.index} digest is not its exact slice",
            )
        if len(window.digest) > _DIGEST_CHAR_CAP:
            raise NewsProDossierError(
                "dossier",
                f"source window {window.index} exceeds "
                f"{_DIGEST_CHAR_CAP} characters",
            )
        covered_end = max(covered_end, window.body_end)
        previous = window
    if covered_end != len(body):
        raise NewsProDossierError(
            "dossier",
            f"complete-source coverage ends at {covered_end}, "
            f"not {len(body)}",
        )


def _build_digest_windows(
    payload: "Mapping[str, Any]",
) -> "tuple[_DossierWindow, ...]":
    """Split the complete selected body into bounded overlapping digests."""
    header = _digest_header(payload)
    _route, body = _source_body(payload)
    allowance = _DIGEST_CHAR_CAP - len(header)
    if allowance < 1 and body:
        raise NewsProDossierError(
            "dossier",
            "source framing leaves no room for the selected article body",
        )
    overlap = min(
        _DOSSIER_WINDOW_OVERLAP_CHARS,
        max(0, allowance - 1),
    )
    pairs = p0_source_chunks(
        {"frame": header, "full_text": body},
        budget_chars=_DIGEST_CHAR_CAP,
        overlap_chars=overlap,
    )
    windows = tuple(
        _DossierWindow(
            index=index,
            body_start=offset,
            body_end=offset + len(str(window_payload["full_text"])),
            digest=(
                str(window_payload["frame"])
                + str(window_payload["full_text"])
            ),
        )
        for index, (offset, window_payload) in enumerate(pairs)
    )
    _validate_dossier_windows(payload, windows, overlap_chars=overlap)
    return windows


def _window_value_key(value: str) -> str:
    return _norm_ws(value).casefold()


def _evenly_spaced_positions(count: int, limit: int) -> "list[int]":
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [0]
    return [
        (position * (count - 1)) // (limit - 1)
        for position in range(limit)
    ]


def _balanced_window_values(
    values_by_window: "Sequence[Sequence[str]]",
    *,
    limit: int,
) -> "tuple[list[str], dict[str, int]]":
    """Deduplicate overlap repeats and retain stable cross-window breadth."""
    groups: "list[tuple[int, list[str]]]" = []
    seen: "set[str]" = set()
    seen_count = 0
    for window_index, values in enumerate(values_by_window):
        group: "list[str]" = []
        for value in values:
            seen_count += 1
            key = _window_value_key(value)
            if not key or key in seen:
                continue
            seen.add(key)
            group.append(value)
        if group:
            groups.append((window_index, group))

    selected: "list[str]" = []
    if len(groups) > limit:
        selected = [
            groups[position][1][0]
            for position in _evenly_spaced_positions(len(groups), limit)
        ]
    else:
        depth = 0
        while len(selected) < limit:
            moved = False
            for _window_index, values in groups:
                if depth < len(values):
                    selected.append(values[depth])
                    moved = True
                    if len(selected) == limit:
                        break
            if not moved:
                break
            depth += 1
    return selected, {
        "seen": seen_count,
        "unique": len(seen),
        "retained": len(selected),
    }


def _merge_dossiers(
    window_dossiers: "Sequence[DossierLLM]",
) -> "tuple[DossierLLM, dict[str, dict[str, int]]]":
    """Merge complete-source extractions without widening the schema."""
    if not window_dossiers:
        raise NewsProDossierError(
            "dossier", "complete-source extraction produced no dossiers")

    facts, facts_count = _balanced_window_values(
        [row.facts_to_keep for row in window_dossiers],
        limit=_DOSSIER_FACTS_MAX,
    )
    numbers, numbers_count = _balanced_window_values(
        [row.allowed_numbers for row in window_dossiers],
        limit=_DOSSIER_NUMBERS_MAX,
    )
    vectors, vectors_count = _balanced_window_values(
        [row.dramatizable_vectors for row in window_dossiers],
        limit=_DOSSIER_VECTORS_MAX,
    )
    entity_values: "dict[str, list[str]]" = {}
    counts: "dict[str, dict[str, int]]" = {
        "facts_to_keep": facts_count,
        "allowed_numbers": numbers_count,
        "dramatizable_vectors": vectors_count,
    }
    for field_name in ("people", "places", "things"):
        values, field_count = _balanced_window_values(
            [
                getattr(row.named_entities, field_name)
                for row in window_dossiers
            ],
            limit=_DOSSIER_ENTITIES_PER_BUCKET_MAX,
        )
        entity_values[field_name] = values
        counts[f"named_entities.{field_name}"] = field_count

    if len(window_dossiers) == 1:
        return window_dossiers[0], counts
    return DossierLLM(
        facts_to_keep=facts,
        allowed_numbers=numbers,
        named_entities=NamedEntities(**entity_values),
        dramatizable_vectors=vectors,
    ), counts


def _dossier_sha256(dossier: DossierLLM) -> str:
    return _sha256(json.dumps(
        dossier.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ))


def _ordered_unique(values: "Sequence[str]") -> "list[str]":
    selected: "list[str]" = []
    seen: "set[str]" = set()
    for value in values:
        key = _window_value_key(value)
        if key and key not in seen:
            selected.append(value)
            seen.add(key)
    return selected


def _source_coverage_receipt(
    payload: "Mapping[str, Any]",
    windows: "Sequence[_DossierWindow]",
    *,
    overlap_chars: int,
    attempts_by_window: "Sequence[int]",
    local_dossiers: "Sequence[DossierLLM]",
    merged_dossier: DossierLLM,
    merge_counts: "Mapping[str, Mapping[str, int]]",
    news_seed_receipt: "Mapping[str, Any] | None" = None,
) -> "dict[str, Any]":
    """Validate and receipt complete selected-body extraction."""
    _validate_dossier_windows(
        payload, windows, overlap_chars=overlap_chars)
    if not (
        len(windows)
        == len(attempts_by_window)
        == len(local_dossiers)
    ):
        raise NewsProDossierError(
            "dossier", "source-window extraction receipt lengths disagree")
    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
        for value in attempts_by_window
    ):
        raise NewsProDossierError(
            "dossier", "every source window requires a completed model call")

    route, body = _source_body(payload)
    header = _digest_header(payload)
    raw_header = _raw_digest_header(payload)
    body_sha = _sha256(body)
    receipt_match: "bool | None" = None
    body_source: "str | None" = None
    rss_content_index: "int | None" = None
    rss_content_count: "int | None" = None
    if news_seed_receipt:
        receipt_body_source = news_seed_receipt.get("body_source")
        receipt_index = news_seed_receipt.get("rss_content_index")
        receipt_count = news_seed_receipt.get("rss_content_count")
        if receipt_body_source not in {
            "rss_full", "url_scrape", "summary_fallback", "summary_only",
        }:
            raise NewsProDossierError(
                "dossier", "meta.news_seed has an invalid body_source")
        if (
            type(receipt_count) is not int
            or receipt_count < 0
            or (
                receipt_index is not None
                and (
                    type(receipt_index) is not int
                    or receipt_index < 0
                    or receipt_index >= receipt_count
                )
            )
        ):
            raise NewsProDossierError(
                "dossier", "meta.news_seed has invalid RSS coordinates")
        expected = {
            "body_chars": len(body),
            "body_bytes_utf8": len(body.encode("utf-8")),
            "body_sha256": body_sha,
        }
        if any(news_seed_receipt.get(key) != value
               for key, value in expected.items()):
            raise NewsProDossierError(
                "dossier",
                "complete-source coverage disagrees with meta.news_seed",
            )
        body_source = str(receipt_body_source)
        rss_content_index = receipt_index
        rss_content_count = receipt_count
        receipt_match = True

    return {
        "schema_version": "scifi_news_pro_source_coverage_v1",
        "coverage_complete": True,
        "source_field": route,
        "body_source": body_source,
        "rss_content_index": rss_content_index,
        "rss_content_count": rss_content_count,
        "body_chars": len(body),
        "body_bytes_utf8": len(body.encode("utf-8")),
        "body_sha256": body_sha,
        "framing_truncated": raw_header != header,
        "framing_original_chars": len(raw_header),
        "framing_original_sha256": _sha256(raw_header),
        "framing_used_chars": len(header),
        "framing_used_sha256": _sha256(header),
        "canonical_source_chars": len(header + body),
        "canonical_source_bytes_utf8": len(
            (header + body).encode("utf-8")
        ),
        "canonical_source_sha256": _sha256(header + body),
        "digest_char_cap": _DIGEST_CHAR_CAP,
        "window_overlap_chars": overlap_chars,
        "window_count": len(windows),
        "news_seed_receipt_match": receipt_match,
        "windows": [
            {
                "index": window.index,
                "body_start": window.body_start,
                "body_end": window.body_end,
                "body_sha256": _sha256(
                    body[window.body_start:window.body_end]
                ),
                "digest_sha256": _sha256(window.digest),
                "dossier_sha256": _dossier_sha256(dossier),
                "attempts": attempts,
            }
            for window, attempts, dossier in zip(
                windows, attempts_by_window, local_dossiers
            )
        ],
        "merge_counts": {
            key: dict(value) for key, value in merge_counts.items()
        },
        "merged_dossier_sha256": _dossier_sha256(merged_dossier),
    }


def _extract_complete_source_dossier(
    technical_fn,
    pack,
    payload: "Mapping[str, Any]",
    *,
    slot_scheduler: Any,
    news_seed_receipt: "Mapping[str, Any] | None" = None,
) -> "tuple[DossierLLM, list[str], dict[str, Any], int]":
    """Extract every bounded source window, then merge deterministically."""
    windows = _build_digest_windows(payload)
    allowance = _DIGEST_CHAR_CAP - len(_digest_header(payload))
    overlap = min(
        _DOSSIER_WINDOW_OVERLAP_CHARS,
        max(0, allowance - 1),
    )
    # Revalidate here so a replaced or monkeypatched builder cannot silently
    # omit the tail before any model call fires.
    _validate_dossier_windows(payload, windows, overlap_chars=overlap)

    fn, box = _counting(technical_fn)
    local_dossiers: "list[DossierLLM]" = []
    attempts_by_window: "list[int]" = []
    dropped: "list[str]" = []
    for window in windows:
        before = box["calls"]
        with _helper_ctx(slot_scheduler, "scifi_news_pro_dossier"):
            local = _pass_dossier(fn, pack, window.digest)
        attempts = box["calls"] - before
        local, local_dropped = _filter_dossier_entities(
            local, window.digest)
        local_dossiers.append(local)
        attempts_by_window.append(attempts)
        dropped.extend(local_dropped)

    dossier, merge_counts = _merge_dossiers(local_dossiers)
    coverage = _source_coverage_receipt(
        payload,
        windows,
        overlap_chars=overlap,
        attempts_by_window=attempts_by_window,
        local_dossiers=local_dossiers,
        merged_dossier=dossier,
        merge_counts=merge_counts,
        news_seed_receipt=news_seed_receipt,
    )
    return (
        dossier,
        _ordered_unique(dropped),
        coverage,
        box["calls"],
    )


#: LABELLED-SECTION EXTRACTION (2026-08-25). Section header -> where its bullet
#: items land in DossierLLM. A tuple means a nested bucket under named_entities.
#:
#: WHY THIS EXISTS. A small local model cannot reliably emit one nested JSON
#: object: gemma-4-E2B-it failed ALL THREE ladder rungs on a live leg with the
#: same error each time -- "no decodable top-level JSON object found" -- after
#: stopping at 503 tokens of a 700-token budget, i.e. it believed it had
#: finished while the object was still unclosed.
#:
#: WHY NOT GRAMMAR-CONSTRAINED DECODING, which was the obvious fix and was
#: REJECTED at r1: under a grammar the legal minimum for DossierLLM is one fact
#: plus three empty buckets, and `facts_to_keep` is never source-checked -- so a
#: 2B model's highest-probability constrained completion sits near that floor.
#: Grammar would have converted a LOUD failure into a SILENT hollow dossier.
#: Syntax is not the same as usefulness.
#:
#: WHY LINES. Nesting is the thing a small model cannot hold; a flat bulleted
#: list under a header is not. Python owns the assembly, so the model is never
#: asked to balance a brace. Operator's own framing: "can't we just say write
#: this text, and the Python puts it right in the JSON." ONE contract for small
#: and big models rather than a small-model fallback lane.
_DOSSIER_SECTION_MAP: "dict[str, Any]" = {
    "FACTS": "facts_to_keep",
    "NUMBERS": "allowed_numbers",
    "PEOPLE": ("named_entities", "people"),
    "PLACES": ("named_entities", "places"),
    "THINGS": ("named_entities", "things"),
    "VECTORS": "dramatizable_vectors",
}

#: Leading bullet/enumeration marks stripped from an item line. Deliberately
#: generous: which glyph a model reaches for is style, not meaning.
#: A bullet marker AND the whitespace after it. The trailing \s+ is
#: load-bearing: without it `**FACTS:**` reads as a bullet (`*`) followed by
#: `*FACTS:**`, and an emphasised header would be eaten as an item.
_DOSSIER_BULLET_RE = re.compile(r"^\s*(?:\*(?!\*)|[-•–—+]|\d+[.)])\s+")
_DOSSIER_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*$")
#: THE HEADER RULE, stated once (r2 QA: "one rule must win"): a line is a
#: header ONLY when nothing follows its colon, or it is a bare known label
#: ("## FACTS"). A colon with content after it is CONTENT -- except a KNOWN
#: label with inline content, which is a NAMED DEFECT (DossierSectionDefect
#: below), never a guess in either direction.
#:
#: group 1 = label, group 2 = the colon (or empty), group 3 = trailing text.
#: The label is GREEDY -- a lazy `{3,20}?` next to the `(.*)$` capture once
#: matched `FACTS:` as label `FAC` + tail `TS:`, silently unmatching EVERY
#: header. Tolerated decoration, all seen in real model output: #-headings,
#: * / _ emphasis (label-edge underscores are stripped at LOOKUP, so
#: `__FACTS__:` resolves -- r2 QA finding 3), surrounding quotes
#: (`"PEOPLE":`), a - / | , qualifier that may carry digits
#: (`PEOPLE - TOP 5:` -- r2 QA finding 4), and a bracketed aside
#: (`FACTS (6):`).
_DOSSIER_HEADER_RE = re.compile(
    r"^\s*#{0,6}\s*[*_]{0,2}\s*[\"']?\s*([A-Za-z_ ]{3,20})"
    r"\s*(?:[-/|,][A-Za-z0-9_ /|,-]{0,30})?"
    r"\s*(?:[\(\[][^)\]]*[\)\]])?"
    r"\s*[\"']?\s*(:?)\s*[*_]{0,2}\s*:?\s*(.*)$")


class DossierSectionDefect(json.JSONDecodeError):
    """A named, RETRYABLE defect in a labelled-section reply.

    Subclasses ``json.JSONDecodeError`` DELIBERATELY -- not because the reply
    is JSON, but because that is the one class the shared ladder's structural
    rung treats as a syntax failure (r2 QA finding 5: a text-mode miss that
    surfaced as a ValidationError skipped that rung and exhausted the ladder
    after two calls despite ``max_attempts=3``). Raising THIS class restores
    the full budget: same prompt at lower temperature first, then the typed
    repair carrying the source and this defect message.

    Raised today for exactly one shape: a KNOWN header with inline content.
    "FACTS: a fact" might be a header plus its item; "PEOPLE: including
    Dr. Smith" mid-FACTS is a fact that starts with a section word. Guessing
    either way is wrong -- the first drops a supplied fact, the second
    HIJACKS the open section and files every later fact as a person. The
    parser therefore refuses to guess:
    loud and retryable beats silently wrong in either direction, and the
    repair prompt tells the model precisely what to change.
    """

    def __init__(self, code: str, lineno: int, line: str) -> None:
        super().__init__(
            "labelled-section defect %s at reply line %d: %r"
            % (code, lineno, line.strip()[:80]),
            line, 0)
        self.defect_code = code


def _dossier_add(out: "dict[str, Any]", target: "Any", item: str) -> None:
    """Append one item to a flat or nested bucket. ONE append path so the
    header-inline and bullet routes cannot drift apart."""
    if isinstance(target, tuple):
        out[target[0]][target[1]].append(item)
    else:
        out[target].append(item)


def parse_dossier_sections(raw: str) -> "dict[str, Any]":
    """Build a DossierLLM-shaped dict from a labelled-section reply.

    THE ONE RULE (r2 QA: "one rule must win"): a line is a header ONLY when
    nothing follows its colon, or it is a bare known label ("## FACTS"). A
    colon with content after it is content -- "Source: Nature" mid-FACTS is a
    fact, not a section break. The single exception is a KNOWN label with
    inline content, which raises :class:`DossierSectionDefect` (see its
    docstring for why neither guess is safe) -- the ONLY exception this
    function ever raises. Everything else is tolerated without raising:
    unknown-label lines, prose outside a section, fences, blank lines, stray
    emphasis.

    Emptiness is NOT decided here -- `DossierLLM.facts_to_keep` carries
    `min_length=1`, so a hollow extraction still fails validation and still
    earns a ladder retry. Swallowing that decision would turn a real miss
    into a silent empty dossier, which is the failure mode that ruled
    grammar-constrained decoding out.

    Duplicate headers ACCUMULATE rather than overwrite: a model that emits
    FACTS twice meant to add facts, and dropping the first block would discard
    real extraction.
    """
    out: "dict[str, Any]" = {
        "facts_to_keep": [],
        "allowed_numbers": [],
        "named_entities": {"people": [], "places": [], "things": []},
        "dramatizable_vectors": [],
    }
    current: "Any" = None
    for lineno, line in enumerate((raw or "").splitlines(), 1):
        if _DOSSIER_FENCE_RE.match(line):
            continue
        # BULLETS ARE TESTED FIRST, and the order is the whole trick. The
        # header pattern is deliberately permissive, permissive enough that
        # `* a fact` also matches it -- so testing headers first silently ate
        # every star-bulleted item as an unknown header.
        is_bullet = bool(_DOSSIER_BULLET_RE.match(line))
        header = None if is_bullet else _DOSSIER_HEADER_RE.match(line)
        # A NUMBERED HEADER ("1. FACTS:") looks like a bullet to the test
        # above, so it lost its header status and every item beneath it was
        # dropped. Promoted back only for KNOWN labels with a colon, so an
        # ordinary numbered fact ("1. the system is portable") stays an item.
        if is_bullet:
            stripped = _DOSSIER_BULLET_RE.sub("", line)
            candidate = _DOSSIER_HEADER_RE.match(stripped)
            if candidate and candidate.group(2) and (
                candidate.group(1).strip().upper()
                .replace(" ", "").strip("*_")
                in _DOSSIER_SECTION_MAP
            ):
                header = candidate
        if header:
            # .strip("*_") at LOOKUP is the __FACTS__: fix (r2 QA finding 3):
            # the emphasis wrapper class eats at most two marks and the label
            # charset includes `_`, so doubled underscores leaked into the
            # key and the section was silently lost.
            key = (header.group(1).strip().upper()
                   .replace(" ", "").strip("*_"))
            has_colon = bool(header.group(2))
            inline = (header.group(3) or "").strip().strip("*_ ").strip()
            known = key in _DOSSIER_SECTION_MAP
            if not has_colon and (not known or inline):
                # No colon and not a bare known label: not a header. This is
                # what keeps a WRAPPED FACT's continuation line from ending
                # its section.
                pass
            elif known:
                if inline:
                    # Refuse to guess -- see DossierSectionDefect.
                    raise DossierSectionDefect(
                        "ambiguous_inline_header", lineno, line)
                current = _DOSSIER_SECTION_MAP[key]
                continue
            elif not inline:
                # A BARE unknown header ("SUMMARY:") ENDS the current section
                # rather than silently absorbing someone else's items.
                current = None
                continue
            # else: an UNKNOWN label with content after its colon is CONTENT
            # ("Source: Nature", "The system: a portable scanner") -- reading
            # these as headers closed the section and discarded everything
            # after, the most destructive shape review found. Fall through.
        if (current is not None and not is_bullet
                and line.strip().endswith(":") and len(line.strip()) <= 48):
            # HEADER-SHAPED BUT UNCLASSIFIABLE (r2 QA finding 4's residue): a
            # short, bare, colon-terminated, unbulleted line that is not a
            # known header -- an exotic label like "KEY TAKEAWAYS 2024:" --
            # reads as a section break, never as data. This check sits OUTSIDE
            # the header branch on purpose: such a line may match the header
            # regex as unknown-label-plus-tail ("2024:" as the tail) and fall
            # through, or miss the regex entirely; both routes must land here.
            # Dropping the odd section is recoverable by validation; storing
            # its header as a fact or its items in the wrong bucket is silent
            # contamination -- the outcome every review round ranked worst.
            current = None
            continue
        if current is None:
            continue
        item = _DOSSIER_BULLET_RE.sub("", line).strip()
        # Strip surrounding markdown emphasis and stray quoting, which models
        # add as decoration and which would otherwise become part of the fact.
        item = item.strip("*_ ").strip()
        if len(item) >= 2 and item[0] == item[-1] and item[0] in "\"'":
            item = item[1:-1].strip()
        if not item:
            continue
        _dossier_add(out, current, item)
    return out


def _dossier_section_repair(*, original_prompt, failed_output, error):
    """Repair prompt for the dossier pass, in ITS OWN format.

    The shared `make_dispatching_repair_factory()` prompts all say "Return ONE
    valid JSON object, no Markdown, no prose" (`nodes/_otr_repair_prompts.py`).
    That directive is correct for
    the eleven callers that DO speak JSON and actively wrong here: it would
    steer the model back to balancing braces on the one extra chance a
    marginal small model gets -- undoing this pass's whole reason for
    existing. Those shared prompts are left untouched precisely because they
    are shared; this pass supplies its own instead.

    THE REPAIR RUNG MUST STILL SEE THE SOURCE. Sending only the failed reply
    would ask the model to redo a SOURCE EXTRACTION with the source removed --
    a blind rung that could only hallucinate or repeat itself, on the last
    attempt before the lane dies.
    The digest is recovered from the ORIGINAL PROMPT rather than closed over,
    so this stays a plain RepairPromptFactory and cannot drift out of sync
    with what the first attempt actually saw.
    """
    reason = str(error) or error.__class__.__name__
    digest = ""
    for row in (original_prompt or []):
        if not isinstance(row, dict):
            continue
        content = str(row.get("content") or "")
        if "SCIENCE STORY:" in content:
            digest = content.split("SCIENCE STORY:", 1)[1].strip()
            break
    return [
        {"role": "system",
         "content": (
             "Your previous reply could not be used: " + reason[:300] + "\n\n"
             "Reply again using LABELLED SECTIONS ONLY -- no JSON, no fences, "
             "no prose. Exactly these six headers, each on its own line, each "
             "followed by one item per line starting with '- ':\n"
             "FACTS:\nNUMBERS:\nPEOPLE:\nPLACES:\nTHINGS:\nVECTORS:\n\n"
             "FACTS must contain at least one non-empty item grounded in the "
             "source. Copy, never invent."
         )},
        {"role": "user",
         "content": (
             ("SCIENCE STORY:\n" + digest + "\n\n") if digest else ""
         ) + "Your previous reply, which could not be used:\n"
             + (failed_output or "")[:2000]},
    ]


def _pass_dossier(technical_fn, pack, digest: str) -> DossierLLM:
    try:
        # LLM slot: technical -- P0 dossier (LABELLED-SECTION extraction;
        # Python assembles the object, see parse_dossier_sections above).
        return structured_call(
            prompt=[
                {"role": "system",
                 "content": _seam(pack, "scifi_news_pro_dossier_system")},
                {"role": "user", "content": f"SCIENCE STORY:\n{digest}"},
            ],
            schema=DossierLLM,
            slot_fn=technical_fn,
            base_temperature=_TEMP["dossier"],
            structural_retry_temperature=_TEMP["dossier"] / 2.0,
            # NOT make_dispatching_repair_factory(): its typed prompts all
            # demand "ONE valid JSON object" -- see _dossier_section_repair.
            repair_prompt_factory=_dossier_section_repair,
            # No post_validator: unverifiable entities and numbers never open
            # a retry (world knowledge cannot be fixed by retrying). They are
            # DROPPED after the call by _filter_dossier_entities, which keeps
            # the copy-never-invent property delete-only.
            max_new_tokens=_MAX_NEW_TOKENS["dossier"],
            helper_name="scifi_news_pro_dossier",
            # Python assembles the object; the model only writes labelled
            # bullets. Everything else about this call -- schema, tolerant
            # validation, the 3-rung ladder, the typed repair -- is unchanged.
            text_parser=parse_dossier_sections,
        )
    except StructuredCallFailedError as exc:
        raise NewsProDossierError(
            "dossier", str(exc.last_error), exc.attempts) from exc


def _pass_pitch(
    creative_fn, pack, dossier: DossierLLM, cards, stance, *, n_max: int,
    language_instruction: str = "",
) -> Pitch:
    card = cards[0]
    user = (
        "SOURCE DOSSIER:\n"
        f"{json.dumps(dossier.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        f"FRAME CARD DEALT: {card['name']} -- {card['shape']}\n\n"
        f"EDITORIAL STANCE: {stance['name']} -- {stance['note']}\n\n"
        f"REQUESTED cast size: {n_max}. This is a REQUEST, not a limit -- use "
        f"as many speaking characters as the story genuinely needs, up to "
        f"{MAX_SPEAKING_CAST}.\nWrite the pitch now."
    )
    try:
        # LLM slot: creative -- P1 pitch.
        return structured_call(
            prompt=ProviderCapacityMessages([
                {"role": "system", "content": _EPLANG.lead_system(
                    _seam(pack, "scifi_news_pro_pitch_system"), language_instruction)},
                {"role": "user", "content": user},
            ]),
            schema=Pitch,
            slot_fn=creative_fn,
            base_temperature=_TEMP["pitch"],
            structural_retry_temperature=round(_TEMP["pitch"] / 2, 2),
            repair_prompt_factory=make_dispatching_repair_factory(),
            post_validator=_make_pitch_validator(cards, n_max),
            max_new_tokens=None,
            helper_name="scifi_news_pro_pitch",
        )
    except StructuredCallFailedError as exc:
        raise NewsProPitchError(
            "pitch", str(exc.last_error), exc.attempts,
        ) from exc


def _cameo_prompt_clause(decision) -> str:
    """The cameo contract as the model sees it, or "" when he is not in.

    Says WHO he is and that he must be one of the cast shapes; says nothing
    about what he wants. His stake is the model's to invent -- that is what
    makes him belong to this story rather than being stapled onto it.
    """
    if decision is None or not decision.lemmy_hit:
        return ""
    return (
        f"RECURRING CAMEO -- this episode includes {LEMMY_NAME}, and he must be "
        f"one of the cast shapes, spelled exactly {LEMMY_NAME}.\n"
        f"He is: {_CAST_TEXT.card_text(_POOLS.LEMMY_PROFILE)}\n"
        f"Give him a real reason to be in THIS story -- his own want and his own "
        f"pressure, like any other character. He is a small part, not the lead.\n"
    )


def _pass_treatment(creative_fn, pack, dossier: DossierLLM, pitch: Pitch,
                    stance, *, n_max: int,
                    provenance: "dict[str, str]",
                    digest: str = "", decision=None,
                    language_instruction: str = "") -> Treatment:
    # On a cameo episode the REQUEST is for the other characters, so the total
    # still reads as the operator asked. A REQUEST throughout: never a cap, and
    # never a refusal if the model returns a different number.
    requested = max(0, n_max - 1) if (
        decision is not None and decision.lemmy_hit) else n_max
    # Without the card's name. It reads like a title, and writers used it as the
    # episode's: "The Last Reading" nine times (PBUG-20261231-01).
    winning = pitch.model_dump(exclude={"frame_card"})
    user = (
        f"SOURCE DOSSIER:\n"
        f"{json.dumps(dossier.model_dump(), ensure_ascii=False, indent=2)}\n\n"
        f"EDITORIAL STANCE: {stance['name']} -- {stance['note']}\n\n"
        f"WINNING PITCH:\n"
        f"{json.dumps(winning, ensure_ascii=False, indent=2)}\n\n"
        f"{_cameo_prompt_clause(decision)}"
        f"REQUESTED cast size: {requested}. This is a REQUEST, not a limit -- "
        f"use as many speaking characters as the story genuinely needs, up to "
        f"{MAX_SPEAKING_CAST}.\n"
        f"Write the treatment now."
    )
    try:
        # LLM slot: creative -- P2b treatment (cast names born here).
        return structured_call(
            prompt=ProviderCapacityMessages([
                {"role": "system",
                 "content": _EPLANG.lead_system(
                     _seam(pack, "scifi_news_pro_treatment_system"),
                     language_instruction)},
                {"role": "user", "content": user},
            ]),
            schema=Treatment,
            slot_fn=creative_fn,
            base_temperature=_TEMP["treatment"],
            structural_retry_temperature=_TEMP["treatment"] / 2.0,
            repair_prompt_factory=make_dispatching_repair_factory(),
            post_validator=_make_treatment_validator(
                dossier, n_max, provenance, digest, decision),
            max_new_tokens=None,
            helper_name="scifi_news_pro_treatment",
        )
    except StructuredCallFailedError as exc:
        raise NewsProTreatmentError(
            "treatment", str(exc.last_error), exc.attempts) from exc


def _news_read_source_anchors(dossier: DossierLLM) -> "tuple[str, ...]":
    """Verbatim strings that would PROVE the factual close named its source.

    Read from this lane's dossier. Names shorter than three characters are
    dropped: a one- or two-letter "entity" matches inside ordinary words and
    would let a close that names nothing pass by accident.
    """
    anchors: "list[str]" = []
    entities = dossier.named_entities
    for bucket in (entities.people, entities.places, entities.things):
        for raw in bucket:
            name = str(raw or "").strip()
            if len(name) >= 3:
                anchors.append(name)
    for raw in dossier.allowed_numbers:
        token = str(raw or "").strip()
        if token:
            anchors.append(token)
    seen: "set[str]" = set()
    ordered: "list[str]" = []
    for anchor in anchors:
        key = anchor.casefold()
        if key not in seen:
            seen.add(key)
            ordered.append(anchor)
    return tuple(ordered)


#: Second-level public suffixes: in www.bbc.co.uk the outlet is "bbc", not
#: "co". Enough for the item links the news feeds carry, and any other
#: publisher that sits under one of these.
_TWO_LEVEL_SUFFIXES = frozenset({
    "co.uk", "ac.uk", "org.uk", "gov.uk", "com.au", "org.au", "edu.au",
    "co.jp", "ac.jp", "or.jp", "co.nz", "co.in", "ac.in", "com.cn", "edu.cn",
})


#: Host labels that name no outlet. A link whose label is one of these gets
#: no outlet anchor at all, rather than a common word ("news") to match.
_GENERIC_HOST_LABELS = frozenset({
    "www", "news", "blog", "blogs", "feed", "feeds", "rss", "home", "media",
    "press", "online", "info", "web", "site", "portal", "science", "research",
    "today", "daily", "latest",
})


def _outlet_label(link: str) -> str:
    """The outlet's name as its item link spells it: the label in front of
    the public suffix ("sciencedaily", "bbc", "mit"), or "" when there is
    no host, or the label is under three characters, all digits (an IP
    address) or a generic word."""
    host = (urlsplit(str(link or "")).hostname or "").lower()
    labels = [label for label in host.split(".") if label]
    if len(labels) < 2:
        return ""
    at = -3 if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_LEVEL_SUFFIXES else -2
    label = labels[at]
    if len(label) < 3 or label.isdigit() or label in _GENERIC_HOST_LABELS:
        return ""
    return label


def _native_close_extra_anchors(dossier: DossierLLM,
                                provenance: "Mapping[str, str] | None") -> "tuple[str, ...]":
    """More ways a close written in another language names its source
    (PBUG-20260929-06). Such a close translates the article's names --
    Saturn becomes 土星, Wales ウェールズ -- and the dossier holds them in
    English only. What survives the translation, measured on 2026-09-29's
    Japanese and Mandarin closes:

    * the OUTLET, which keeps its Latin spelling ("根据 ScienceDaily 报道",
      "BBCニュースは"). The pass's own seam asks the close to name who
      reported the find, "a researcher, institution, or publication", so a
      close naming the publication did what it was asked. It is read from
      the item link, never from the feed title, whose segments are generic
      ("Latest Science News", "Machine learning");
    * the DIGITS of a number phrase: "200 years" is written 200年. Only a
      run of three or more digits counts (a lone 10 would match anything),
      thousands separators folded ("1,200" is 1200), and never the year of
      the item's own date, which a close could say without naming anything.
    """
    extra: "list[str]" = []
    outlet = _outlet_label((provenance or {}).get("link", ""))
    if outlet:
        extra.append(outlet)
    item_years = set(re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)",
                                str((provenance or {}).get("date", ""))))
    for raw in dossier.allowed_numbers:
        token = re.sub(r"(?<=\d)[,\u00a0\u202f ](?=\d{3}(?!\d))", "",
                       _folded_for_matching(str(raw or "")))
        for run in re.findall(r"\d{3,}", token):
            if run not in item_years:
                extra.append(run)
    return tuple(dict.fromkeys(extra))


def _make_news_read_validator(dossier: DossierLLM, cast_names: "list[str]", *,
                              provenance: "Mapping[str, str] | None" = None,
                              language_iso: str = "en",
                              native_names: "Mapping[str, Sequence[str]] | None" = None):
    """The source-attribution gate this pass shipped without.

    P6's codex twin has verified and cleaned its coda since it was built;
    this lane passed NO post_validator at all, so the pro lane's closing read
    -- the one that tells a listener where the fact stopped and the fiction
    started -- was never checked for naming its source or for leaking a
    fictional character into a factual report.

    Both findings are PROVENANCE, not prose: whether a real source is named,
    and whether the fact/fiction boundary held. Length, register, sentence
    count and craft are not inspected and never will be here -- THE LAW.
    """
    anchors = _news_read_source_anchors(dossier)
    # A NAME THE SOURCE ITSELF USES IS NEVER FICTION, even when the cast
    # borrowed it (PBUG-20260829-20). This lane builds its characters FROM the
    # article's entities, so a real person named in the source routinely ends
    # up in `cast_names` too -- and the factual close, correctly naming him,
    # must not be rejected as "naming invented characters": no retry could
    # rescue that, because the answer was never wrong.
    #
    # Subtracting the anchors keeps the real check intact: a character the
    # source never mentions, appearing in a factual report, is still caught.
    # Matched on whole WORDS of each anchor, not the whole anchor string: the
    # cast typically carries the SURNAME ("Pataranutaporn") while the dossier
    # holds the full name ("Pat Pataranutaporn"), so exact comparison misses
    # the very case this exists for. Word-level equality (never substring)
    # keeps it precise -- "Ada" is not exempted by an anchor "Adam Smith".
    # The words are split on anything that is not a letter or digit of ANY
    # script (and on underscores, as before): split on ASCII alone, "José
    # García" exempted "jos" and "garc", and a Spanish close naming García
    # was refused as invention. Both sides are NFKC first, so a name written
    # with a separate combining accent still equals its composed spelling.
    #
    # The source's names as the episode's own script writes them
    # (`_pass_native_names`) are attested too: a real person the cast
    # borrowed is written in katakana in a Japanese close, and the Latin
    # anchor alone could not vouch for him.
    native = tuple(dict.fromkeys(
        unicodedata.normalize("NFKC", str(r or "")).strip()
        for rs in (native_names or {}).values() for r in rs
        if str(r or "").strip()))
    _source_attested = set()
    for _a in anchors + native:
        _a = unicodedata.normalize("NFKC", str(_a or "").strip())
        if not _a:
            continue
        _source_attested.add(_a.casefold())
        for _w in re.split(r"(?:[^\w'-]|_)+", _a):
            if len(_w) >= 3:
                _source_attested.add(_w.casefold())
    fiction = tuple(
        name for name in (str(n or "").strip() for n in cast_names)
        if len(name) >= 3
        and unicodedata.normalize("NFKC", name).casefold() not in _source_attested
    )
    # The source check reads the close in whatever language the episode is
    # in; see `_anchor_re` and `_folded_for_matching`. The invented-name
    # check below keeps `_word_re` on purpose: in a Japanese or Chinese
    # episode a real person the cast borrowed is written in the episode's
    # own script, which nothing here can yet vouch for, so a boundary that
    # found more names there would refuse more real people. The cost, until
    # the dossier carries localized names: in Japanese and Chinese it misses
    # an invented name written flush against a particle ("Dex Mercerの").
    #
    # A close in another language may also name its source by the outlet or
    # by a number phrase's digits (`_native_close_extra_anchors`). English
    # closes are held to the dossier's own names and numbers, as before, and
    # the extras never stand in for an empty dossier: that close is pardoned
    # (below), and an outlet-only demand would turn the pardon into a refusal.
    # They never widen the real-name exemption either.
    extra = ()
    if anchors and str(language_iso or "").strip().lower() not in ("", _EPLANG.ENGLISH_ISO):
        extra = tuple(a for a in _native_close_extra_anchors(dossier, provenance)
                      if a.casefold() not in {x.casefold() for x in anchors})
    # A native spelling names the source as surely as the Latin one, in a
    # close that writes nothing in Latin letters.
    looked_for = anchors + extra + tuple(
        n for n in native if n.casefold() not in {x.casefold() for x in anchors + extra})
    anchor_patterns = [_anchor_re(_folded_for_matching(a)) for a in looked_for]

    def _check(read: NewsCloseRead) -> "str | None":
        text = _norm_ws(read.news_close_read)
        folded = _folded_for_matching(text)
        findings: "list[str]" = []
        # An empty dossier cannot prove anything, so it does not accuse:
        # a close is only asked to name a source when a source was indexed.
        if anchors and not any(p.search(folded) for p in anchor_patterns):
            # The close and the anchors it was checked for ride along, so a
            # failure explains itself: the log and the raised error say what the
            # close had actually said.
            findings.append(
                "the closing read never names the real source -- none of the "
                "dossier's entities or numbers appears in it, so the listener "
                "is never told where the fact stopped and the fiction "
                "started. Name at least one of them verbatim (looked for: %s; "
                "the close read: \"%s\")" % (
                    ", ".join(looked_for[:6]) + (" ..." if len(looked_for) > 6 else ""),
                    text[:120] + ("..." if len(text) > 120 else ""))
            )
        spoken_fiction = [n for n in fiction if _word_re(n).search(text)]
        if spoken_fiction:
            findings.append(
                "the closing read is a FACTUAL report and it names invented "
                f"characters ({', '.join(sorted(spoken_fiction))}). Report "
                "only what the source says, using the source's own names"
            )
        return "; ".join(findings) if findings else None

    return _check


def _pass_news_read(
    technical_fn,
    pack,
    dossier: DossierLLM,
    provenance: "dict[str, str]",
    digest: str,
    cast_names: "list[str]",
    language_instruction: str = "",
    language_iso: str = "en",
    native_names: "Mapping[str, Sequence[str]] | None" = None,
) -> NewsCloseRead:
    """Author one source-grounded factual close through a typed ladder."""
    # `cast_names` is NOT listed here (PBUG-20260824-01 Class B). The
    # validator below still checks every name -- see `_make_news_read_validator`,
    # which receives `cast_names` independently -- but showing a small local
    # model the exact tokens it must not emit is a distractor it does not
    # reliably resist, the same reasoning `_script_user_prompt` already applies
    # to `news_close_read` (2026-08-18). Keep both call sites honest if this
    # changes: the validator's copy is the only one that may see the names.
    user = (
        "SOURCE DOSSIER:\n"
        + json.dumps(dossier.model_dump(), ensure_ascii=False, indent=2)
        + "\n\nPROVENANCE: "
        + json.dumps(provenance, ensure_ascii=False)
        + "\n\nBOUNDED SOURCE PREVIEW (names and numbers may be quoted; "
        + "the dossier above owns complete-source coverage):\n"
        + digest
        + (
            # The source's names as this language writes them, so the close
            # names its source in a spelling the check can find.
            "\n\nSOURCE NAMES IN THIS LANGUAGE (write them this way):\n"
            + json.dumps({k: list(v) for k, v in native_names.items()},
                         ensure_ascii=False, indent=2)
            if native_names else ""
        )
        + (
            # NOBODY REPORTED A TYPED PREMISE; the seam asks who did (see
            # `_otr_source_payload.NO_NAMED_SOURCE_NOTE`).
            "\n\n" + _osp.NO_NAMED_SOURCE_NOTE
            if not _osp.names_a_source(provenance.get("source"),
                                       provenance.get("link")) else ""
        )
        + "\n\nWrite the closing news read now."
    )
    try:
        # LLM slot: technical -- source-grounded factual close.
        return structured_call(
            prompt=ProviderCapacityMessages([
                {
                    "role": "system",
                    "content": _EPLANG.lead_system(
                        _seam(pack, "scifi_news_pro_news_read_system"),
                        language_instruction),
                },
                {"role": "user", "content": user},
            ]),
            schema=NewsCloseRead,
            slot_fn=technical_fn,
            base_temperature=0.20,
            structural_retry_temperature=0.10,
            repair_prompt_factory=make_dispatching_repair_factory(),
            post_validator=_make_news_read_validator(
                dossier, cast_names, provenance=provenance, language_iso=language_iso,
                native_names=native_names),
            max_new_tokens=None,
            helper_name="scifi_news_pro_news_read",
        )
    except StructuredCallFailedError as exc:
        raise NewsProTreatmentError(
            "news_read", str(exc.last_error), exc.attempts
        ) from exc


class CharacterAliases(BaseModel):
    """The labels one character will actually be called in the script."""

    name: str
    aliases: "list[str]" = Field(default_factory=list)


class CastAliases(BaseModel):
    """Every character's spoken-label set, authored by the cast's own author."""

    characters: "list[CharacterAliases]" = Field(default_factory=list)


#: INLINE, NOT A PACK SEAM, AND DELIBERATELY SO. Adding a required seam key
#: would change every pack, and a frozen embedded pack is sealed by a sha256
#: receipt -- the 2026-08-17 panel killed exactly that shape of change because
#: it bricks every frozen pack. This pass is new, small, and optional, so it
#: carries its own instruction rather than taxing the pack format.
_CAST_ALIAS_SYSTEM = (
    "You name characters for a radio drama. You are given the locked cast of "
    "one episode. For each character, list the OTHER labels a script would "
    "naturally use for them in a speaker position -- what the other "
    "characters would call them out loud. Include the surname on its own when "
    "people would use it, a title with the surname, a first name, and any "
    "nickname or short form that fits the character. Do not invent a new "
    "character, do not return a label for anyone not listed, and never return "
    "a label that could mean two different people in this cast. Return the "
    "canonical name exactly as given, with its aliases."
)


def _pass_cast_aliases(technical_fn, pack, treatment: Treatment,
                       language_instruction: str = "") -> "dict":
    """Ask the cast's own author what it will call each character.

    WHY THIS PASS EXISTS (operator, 2026-08-24): *"deterministic py is too
    strict and may not catch edge cases -- asking an llm to look for aliases
    and who this person is may be more natural."* And he is right about the
    phenomenon: *"sometimes people like to call each other by their own last
    name."* The same model that invented "Dr. Haorong Chen" writes "DR. CHEN"
    four lines later, and no token rule predicts a nickname.

    ONCE PER EPISODE, NOT PER LINE. The parser stays pure -- it receives these
    as DATA -- so one script always parses one way, which a model call inside
    identity resolution could never promise.

    BEST-EFFORT BY CONSTRUCTION, AND THAT IS THE POINT. A pass that can refuse
    would trade one 60%-failure lane for another, so every failure here
    degrades to the deterministic aliases instead of raising. It also cannot
    widen anything dangerously: `SpeakerRoster` holds these to the same
    ambiguity guard as the derived ones, so an alias claimed by two characters
    is suppressed for BOTH and a label naming nobody is dropped.
    """
    roster = [
        {"name": shape.name, "role": shape.role}
        for shape in treatment.cast_shapes
    ]
    user = (
        "LOCKED CAST:\n"
        + json.dumps(roster, ensure_ascii=False, indent=2)
        + "\n\nList each character's spoken labels now."
    )
    try:
        # LLM slot: technical -- naming judgment, no story content.
        result = structured_call(
            prompt=ProviderCapacityMessages([
                {"role": "system", "content": _EPLANG.lead_system(
                    _CAST_ALIAS_SYSTEM, language_instruction)},
                {"role": "user", "content": user},
            ]),
            schema=CastAliases,
            slot_fn=technical_fn,
            base_temperature=0.10,
            structural_retry_temperature=0.0,
            repair_prompt_factory=make_dispatching_repair_factory(),
            max_new_tokens=None,
            helper_name="scifi_news_pro_cast_aliases",
        )
    except Exception as exc:  # noqa: BLE001 -- degrade, never refuse
        log.info("[scifi_news_pro] cast alias pass declined (%s); using "
                 "derived aliases only", exc)
        return {}
    out: "dict[str, list[str]]" = {}
    for row in result.characters:
        name = str(row.name or "").strip()
        if not name:
            continue
        labels = [str(a).strip() for a in (row.aliases or [])]
        # A label carrying a colon would be read as a row delimiter, and one
        # equal to ANNOUNCER would shadow the show's frame.
        keep = [a for a in labels
                if a and ":" not in a
                and _speaker_identity_key(a) != _speaker_identity_key(
                    ANNOUNCER_NAME)]
        if keep:
            out.setdefault(name, []).extend(keep)
    return out


#: The episode languages whose closing read writes EVERY source name in its
#: own script -- MIT as एमआईटी, Jonathan Bow as ジョナサン・ボウ -- so the
#: source check has no Latin spelling to match (PBUG-20260929-06). Mandarin
#: closes often keep "ScienceDaily" and "BBC" in Latin letters, which still pass
#: on the outlet anchor; a close that writes a name in Hanzi (麻省理工学院)
#: needs the native spelling or the check refuses it (review, 2026-11-29).
#: Spanish, French, Italian and Portuguese write names as the source does.
_NATIVE_SCRIPT_ISOS = frozenset({"hi", "ja", "zh"})

#: The pass's prompt lives here, not in the pack: a new key in the frozen
#: scifi_news_pro pack JSON would change the pack every embedded receipt pins.
_NATIVE_NAMES_SYSTEM = (
    "You transliterate source names for a radio news read. You are given the "
    "episode's language and a list of names from a science news source: "
    "people, places, institutions and publications. For each name, write how "
    "a {language} news reader would WRITE it in the {language} script, by "
    "sound -- a transliteration, the way a {language} newspaper prints a "
    "foreign name. Give one to three spellings per name, the most common "
    "first. Do not translate a name into an ordinary word, do not add titles, "
    "and do not return a name that is not in the list. Return each name "
    "exactly as given, with its spellings."
)


class NativeNameRow(BaseModel):
    """One source name and how the episode's script writes it."""

    name: str
    spellings: "list[str]" = Field(default_factory=list)


class NativeNames(BaseModel):
    """Every source name the close may be checked for, in the episode's script."""

    rows: "list[NativeNameRow]" = Field(default_factory=list)


def _is_han(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x3FFFF)


def _native_name_ok(text: str) -> bool:
    """A spelling the close may be checked for: non-empty, at most 60
    characters, written with letters outside ASCII (a Latin spelling is the
    dossier's own anchor already), at least two letters, and never three or
    fewer Han characters -- 研究者 ("researchers") is an ordinary word a close
    naming nothing could contain, while a two-kana ボウ or a Devanagari
    एमआईटी is a transliteration and nothing else."""
    value = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not value or len(value) > 60:
        return False
    letters = [ch for ch in value if unicodedata.category(ch).startswith("L")]
    if len(letters) < 2 or all(ch.isascii() for ch in letters):
        return False
    han = [ch for ch in letters if _is_han(ch)]
    if len(han) == len(letters) and len(han) <= 3:
        return False
    return True


def _pass_native_names(technical_fn, dossier: DossierLLM,
                       provenance: "Mapping[str, str] | None", *,
                       language_label: str,
                       language_instruction: str = "") -> "dict[str, list[str]]":
    """How the episode's script writes the source's names (PBUG-20260929-06).

    A Hindi or Japanese close transliterates every name -- "एमआईटी न्यूज के
    अनुसार" is MIT News -- and the source check knew only the dossier's Latin
    spellings, so a close that named its source correctly was refused twice
    and the episode died (two of the 2026-09-29 soak's 57 legs, its only
    failure). The repair prompt had already shown the model the Latin anchors
    and it transliterated again, as the language row tells it to; a sentence
    asking it to keep Latin spellings loses that fight. So the spellings are
    asked for once, from the technical model, and become both the vocabulary
    the close is written with and the strings the check looks for.

    A SIDE DICT, NOT A DOSSIER FIELD (design contrarian, 2026-09-30): the
    dossier's dump is the pitch, treatment and news-read prompt and the
    coverage hash, so a new field would change every episode's prompts, and
    a multi-window merge rebuilds the dossier from its four fields and would
    drop it. TRANSLITERATIONS ONLY: the check accepts any one anchor, and a
    translation ("researchers") is an ordinary word.

    Best-effort by construction, like the cast-alias pass: a failure degrades
    to the dossier's own anchors, never to a refusal. Python judges the reply:
    only names that were asked for, only spellings that pass
    :func:`_native_name_ok`, at most three each.
    """
    entities = dossier.named_entities
    wanted: "list[str]" = []
    for bucket in (entities.people, entities.places, entities.things):
        for raw in bucket:
            name = str(raw or "").strip()
            if len(name) >= 3:
                wanted.append(name)
    outlet = _outlet_label((provenance or {}).get("link", ""))
    if outlet:
        wanted.append(outlet)
    # One entry per name however it is cased: the outlet label "mit" and the
    # place "MIT" are one name, spelled the dossier's way.
    by_key: "dict[str, str]" = {}
    for name in wanted:
        by_key.setdefault(unicodedata.normalize("NFKC", name).casefold(), name)
    wanted = list(by_key.values())
    if not wanted:
        return {}
    label = str(language_label or "").strip() or "the episode's"
    user = (
        "EPISODE LANGUAGE: " + label
        + "\n\nSOURCE NAMES:\n" + json.dumps(wanted, ensure_ascii=False, indent=2)
        + "\n\nWrite each name's " + label + " spellings now."
    )
    try:
        # LLM slot: technical -- spelling judgment, no story content.
        result = structured_call(
            prompt=ProviderCapacityMessages([
                {"role": "system", "content": _EPLANG.lead_system(
                    _NATIVE_NAMES_SYSTEM.replace("{language}", label),
                    language_instruction)},
                {"role": "user", "content": user},
            ]),
            schema=NativeNames,
            slot_fn=technical_fn,
            base_temperature=0.10,
            structural_retry_temperature=0.0,
            repair_prompt_factory=make_dispatching_repair_factory(),
            max_new_tokens=None,
            helper_name="scifi_news_pro_native_names",
        )
    except Exception as exc:  # noqa: BLE001 -- degrade, never refuse
        log.warning("[scifi_news_pro] native spellings pass declined (%s); the "
                    "close is checked on the dossier's own names", exc)
        return {}
    out: "dict[str, list[str]]" = {}
    for row in result.rows:
        key = by_key.get(unicodedata.normalize("NFKC", str(row.name or "")).strip().casefold())
        if not key:
            continue
        keep: "list[str]" = list(out.get(key, ()))
        for raw in row.spellings or []:
            value = unicodedata.normalize("NFKC", str(raw or "")).strip()
            if _native_name_ok(value) and value not in keep:
                keep.append(value)
        if keep:
            out[key] = keep[:3]
    return out


def _script_user_prompt(
    treatment: Treatment,
    digest: str,
    envelope: SceneEnvelope,
    cast_names: "list[str]",
) -> str:
    cast_block = "\n".join(
        f"- {shape.name} ({shape.role}): wants {shape.want}; "
        f"pressure {shape.pressure}; register: {shape.register}"
        for shape in treatment.cast_shapes
    )
    return (
        "TREATMENT:\n"
        # `news_close_read` is EXCLUDED on purpose (2026-08-18). By the time
        # this prompt is built, `treatment.news_close_read` already holds the
        # real factual close -- see `run_scifi_news_pro_episode`, which runs
        # `_pass_news_read` and copies its result onto `treatment` BEFORE
        # calling `_pass_script`. Dumping it here would put the finished
        # real-world fact directly in the script writer's own context while
        # the system prompt simultaneously tells it never to state one in the
        # outro or CODA -- a distractor a small local model does not reliably
        # resist. It stays a live field on `Treatment` for every OTHER
        # consumer (ledger assembly, receipts); only this one dump excludes it.
        + json.dumps(
            treatment.model_dump(exclude={"news_close_read"}),
            ensure_ascii=False, indent=2,
        )
        + "\n\nCAST (the only legal speakers besides ANNOUNCER; use these "
        + f"canonical roster labels):\n{cast_block}\n\n"
        + "BOUNDED SOURCE PREVIEW (fiction fuel; the treatment's dossier "
        + f"owns complete-source coverage):\n{digest}\n\n"
        + f"SHAPE: this episode runs {envelope.scene_count} scene"
        + ("s" if envelope.scene_count != 1 else "")
        + ". Let each scene run as long as it needs; never count, pad, "
        + "compress, or mention a word quota.\n\n"
        + "FORMAT REMINDER: every nonblank row uses one structural label: "
        + "TITLE, MUSIC, SCENE, ANNOUNCER, a cast roster label, CODA, or END. "
        + "Spoken text may use quotation marks and internal colons, never "
        + "parentheses or brackets, stage directions, or delivery or sound "
        + "notes. Add no unlabelled stage-direction rows. ANNOUNCER speaks only in the intro and outro. End in "
        + "this order: ANNOUNCER outro, CODA, closing MUSIC, END. The ANNOUNCER "
        + "outro and CODA both stay strictly in-story -- no real-world "
        + "statistic, date, named institution, or named real person in either "
        + "one; the factual close is a separate row the producer appends "
        + "after your CODA line.\n\n"
        # THE SHOW'S OWN GENRE, because this lane's MUSIC rows are AUTHORED and
        # the operator ruled (2026-09-12) that an authored row is NOT overridden
        # by the composed genre row. So the row has to be right where it is
        # written. Without this the model had nothing naming the bank's music
        # and the format example below scores a gardening programme with a
        # fiddle -- it wrote "Tense strings, pulsating rhythm" against a TR-909
        # head, and the engine resolved that contradiction toward the strings.
        # Empty string for any bank with no declared groove, so this is inert
        # everywhere else.
        + _music_brief_line()
        + "Write the complete episode now."
    )


def _music_brief_line() -> str:
    """The bank's declared music as a prompt paragraph, or "". Split out so the
    import stays local to the one caller that needs it (this module is imported
    at node-registration time and the palette is not on that path)."""
    try:
        from ._otr_music_palette import authored_music_brief
    except ImportError:  # noqa: BLE001 -- degrade, never refuse a render
        return ""
    line = authored_music_brief("scifi_news_pro")
    return (line + "\n\n") if line else ""


_TITLE_LINE_RE = re.compile(r"^\s*TITLE\s*:", re.IGNORECASE)
_END_LINE_RE = re.compile(r"^\s*END\s*\.\s*$", re.IGNORECASE)


def _strip_conversational_wrapper(raw: str) -> str:
    """Drop the chatter a model wraps around the script -- never the script.

    The markup format's OWN skeleton is TITLE: first, END. last. So anything
    BEFORE the first TITLE: line, or AFTER the END. line, is by definition not
    part of the episode: it is the model talking to us about the episode.

    A live 420-word run showed a chatty model opening its otherwise valid
    episode with a sentence announcing that it would now write the script.
    -> BAD_LINE_SHAPE (line 1) + SKELETON_BREAK (TITLE is not the first line).
    The markup ladder is a RAW-TEXT pass -- there is no schema to constrain the
    shape -- so it simply re-asked, five times, and the model politely announced
    itself every single time. Five full episode generations, then a dead leg,
    because of one sentence of throat-clearing in front of a script that was
    otherwise fine.

    This is NOT Python authoring story text, and it is not a shim: it removes a
    conversational wrapper the model put AROUND the artifact, exactly as
    `_strip_reasoning_tags` already removes a <think> preamble in the OpenRouter
    backend. Same class -- a chatty/reasoning model wraps its answer. Python owns
    the SHAPE; the LLM owns the WORDS, and not one word of the script is touched.

    Fail-safe by construction: if there is no TITLE: line at all we return the
    text UNCHANGED, so a genuinely malformed draft still raises its real defects
    (SKELETON_BREAK) instead of being silently massaged into something else.
    """
    if not raw:
        return raw
    lines = raw.splitlines()

    start = next(
        (i for i, ln in enumerate(lines) if _TITLE_LINE_RE.match(ln)), None)
    if start is None:
        return raw  # no script here -- let the parser report the real defects

    end = next(
        (i for i in range(len(lines) - 1, start - 1, -1)
         if _END_LINE_RE.match(lines[i])), None)
    stop = (end + 1) if end is not None else len(lines)

    if start == 0 and stop == len(lines):
        return raw  # already clean -- byte-identical, never touched

    trimmed = "\n".join(lines[start:stop])
    log.info(
        "[scifi_news_pro] stripped a conversational wrapper: %d line(s) before "
        "TITLE:, %d after END. (the script itself is untouched)",
        start, len(lines) - stop,
    )
    return trimmed


#: A token that OPENS with one of these is a stage direction wearing a label,
#: not a speaker. ``*`` joined ``(`` and ``[`` on 2026-08-12 -- see
#: :func:`_standalone_stage_direction_repair_note`.
_STAGE_DIRECTION_PREFIXES = ("(", "[", "*")

#: The two defect codes a stage-direction-shaped row can raise. Compared as ENUM
#: MEMBERS, never as strings: ``NewsProParseDefect`` is a plain ``enum.Enum``, not
#: a ``str`` enum, so ``defect.code in ("UNKNOWN_SPEAKER", ...)`` is False
#: FOREVER -- the note would silently never fire and every stage-direction leg
#: would burn its four attempts again, from code that reads correctly.
#:
#: ``SKELETON_BREAK`` IS DELIBERATELY ABSENT and listing it would be dead code.
#: Every ``skeleton()`` detail in ``_otr_scifi_news_pro_markup`` is a descriptive English
#: sentence that merely CONTAINS the token -- the row reads ``character line
#: (*SFX) after the last scene`` -- so it can never open with a marker. It was
#: briefly listed here on 2026-08-12 and matched nothing. Nothing is lost: a
#: stage-direction row that trips a skeleton break always raises
#: ``UNKNOWN_SPEAKER`` for the same line first.
_STAGE_DIRECTION_CODES = (
    NewsProParseDefect.BAD_LINE_SHAPE,
    NewsProParseDefect.UNKNOWN_SPEAKER,
)


def require_ledger_save(led, what: str) -> None:
    """Save the ledger and REFUSE if it did not land.

    ``Ledger.save()`` returns the path on success and **None on failure, and
    never raises** (`production_ledger.py`). So a bare ``led.save()`` is a write
    that can silently not happen -- and the ledger is the source of truth every
    downstream node reads from DISK. A boundary that "saved" without saving
    hands the next node stale or absent state and the render goes wrong
    somewhere else entirely, with nothing pointing back here.

    This is the third form of one defect this session: PBUG-20260812-02 (a
    value that could not serialize), PBUG-20260812-04 (a model reaching the
    ledger), and the deal receipt that could silently not persist. In each case
    the write failed quietly and the consequence surfaced far away.

    Use at REQUIRED boundaries -- where the next stage reads what this one
    wrote. Diagnostic checkpoints may still warn and continue, but they must
    say so out loud rather than swallowing the result.
    """
    if led.save() is None:
        raise NewsProError(
            "ledger_save",
            "the ledger did not persist after %s -- refusing to continue, "
            "because every downstream node reads it from disk and would read "
            "stale or missing state. The preceding [OTR_Ledger] warning names "
            "the cause and the offending field." % what,
        )


#: THE PARSER'S OWN IDENTITY RULE, IMPORTED -- not a second copy of it.
#: Until 2026-08-24 this was a hand-written duplicate of `_Parse._speaker_key`.
#: The two agreed by luck, and nothing made them keep agreeing; Bug Bible
#: 12.132 verify-condition 3 asks for exactly one matcher, so this is now an
#: alias for the module that owns the rule.
_speaker_identity_key = speaker_identity_key


#: LEMMY's name, from the ONE profile that owns his identity. Never a literal
#: here -- the cameo is a recurring character and his name is a fact of the
#: show, not of this lane.
LEMMY_NAME = _POOLS.LEMMY_PROFILE["name"]

_LEMMY_IDENTITY_KEY = _speaker_identity_key(LEMMY_NAME)


def _is_lemmy(value: str) -> bool:
    """Whether ``value`` names the cameo, under the parser's own identity rule.

    Always this, never ``== "LEMMY"``. The model writes cast names and script
    speaker labels in whatever case and spacing it likes, and the parser already
    folds both; a raw comparison here would silently fail to recognize him and
    the lane would deal a second voice to a second Lemmy.
    """
    return _speaker_identity_key(value) == _LEMMY_IDENTITY_KEY


def _resolves_to_cast(label: str, roster) -> bool:
    """Whether ``label`` names someone on the roster, the parser's way.

    It asks the roster itself rather than re-implementing the lookup ladder
    (exact, then the parenthetical fallback): a copy goes stale the moment
    `on_speaker` grows a rung.

    WHY A STALE COPY IS A LIVE BUG AND NOT A TIDINESS ISSUE: this function is
    what decides whether the repair rung says "restore this real character's
    canonical label and KEEP THE DIALOGUE" or falls through to "fold or omit
    this row". If the parser accepts a label this says is unresolvable, the
    model is told to DELETE A LINE THE PARSER WOULD HAVE TAKEN.

    ``roster`` is a `SpeakerRoster` built by the parser's own constructor.
    """
    return roster.names_a_cast_member(label)


def _undecorated_label(label: str) -> str:
    """A decorated speaker label with its decoration removed, else ``""``.

    ``*Ada`` -> ``Ada``; ``(NARRATOR)`` -> ``NARRATOR``; ``Ada`` -> ``""``,
    because an undecorated label is not this note's business.

    Only ever called with an ``UNKNOWN_SPEAKER`` detail, which the parser sets
    to the SUPPLIED LABEL alone. It must not be pointed at a ``BAD_LINE_SHAPE``
    detail, which is a line fragment (``line[:80]``) rather than a label.

    ONLY THE CLOSER THAT MATCHES THE OPENER comes off. Stripping any trailing
    bracket instead turns ``*Ada (Engineer)`` into ``Ada (Engineer`` -- it eats
    the role parenthetical's own closer, the roster lookup misses, and a real
    character is handed the delete-me rule. The trailing role parenthetical is
    the PARSER's to resolve (`_strip_role_parenthetical`), not this function's.
    """
    token = str(label).strip()
    if not token.startswith(_STAGE_DIRECTION_PREFIXES):
        return ""
    opener = token[0]
    closer = {"(": ")", "[": "]", "*": "*"}[opener]
    # A RUN, NOT A CHARACTER. The local models emit the DOUBLE-asterisk shape,
    # and stripping exactly one opener and one closer would mangle it rather
    # than undecorate it: `**Ada**` would come back as `*Ada*` and
    # `**DR. CHEN**, urgent` as `*DR. CHEN**, urgent`. Neither would ever hit
    # the roster, so a REAL cast member wearing `**` would fall through to the
    # stage-direction branch and the model would be told to fold or omit the
    # line -- deleting a real character's dialogue.
    # Brackets and parentheses do not nest this way in a speaker label, so the
    # run is only ever consumed for the asterisk family.
    if opener == "*":
        while token.startswith(opener):
            token = token[1:]
        token = token.strip()
        while token.endswith(closer):
            token = token[:-1]
        return token.strip()
    token = token[1:].strip()
    if token.endswith(closer):
        token = token[:-1].strip()
    return token


def _standalone_stage_direction_repair_note(defects, *, cast_names):
    """Give the repair rung an explicit rule for illegal stage-direction rows.

    The parser reports the offending source row and line number. Keep that
    evidence in the repair instruction so a retry repairs the named format
    defect instead of regenerating a similarly shaped whole-play artifact.

    THE NOTE MUST ALSO FIRE ON A STAGE DIRECTION THAT PARSES AS A SPEAKER
    (PBUG-20260812-03). A model that writes ``*SFX: ...`` has a colon, so the
    row parses as a SPEAKER and the defects are ``UNKNOWN_SPEAKER: *SFX`` and
    ``SKELETON_BREAK``, not ``BAD_LINE_SHAPE``. A note keyed only on
    ``BAD_LINE_SHAPE`` whose detail opens with ``(`` or ``[`` would return
    "", the repair rung would get only the generic "repair the defects
    below", the model would re-emit the same shape attempt after attempt, and
    the episode would die in the writer having never reached a video engine.

    STILL DELIBERATELY NARROW where it matters: the note only fires when the
    offending TOKEN actually looks like a stage direction. An
    ``UNKNOWN_SPEAKER`` for a misspelled cast name must NOT be told to fold the
    row into a neighbouring line -- that would be wrong advice, and losing a
    real character's line is worse than the failure it replaces.

    ``cast_names`` IS WHAT MAKES THAT PROMISE TRUE, and the shape check alone
    did not. ``_canonicalize_transport_line`` strips only BALANCED decoration,
    so a real cast member wearing a stray unmatched marker -- ``*Ada: Hello`` --
    survives to the roster lookup, misses, and raises ``UNKNOWN_SPEAKER: *Ada``:
    a real character's line that LOOKS exactly like a stage direction.

    SO THERE ARE TWO RULES, NOT ONE RULE AND A MUTE BUTTON. Going silent on a
    roster hit would hand back the generic "repair the defects below", which
    is exactly the instruction that fails attempt after attempt. A decorated
    REAL name has an obvious, safe repair -- restore the canonical label and
    keep the dialogue -- so say that instead.

    Both branches take their token from ``UNKNOWN_SPEAKER`` details only.
    ``BAD_LINE_SHAPE`` carries a LINE FRAGMENT rather than a label, so a roster
    lookup against it is a category error and is not attempted.
    """
    roster = build_speaker_roster(cast_names)

    # ONE NOTE PER DEFECT CLASS, NOT ONE NOTE PER TURN. Returning on the first
    # matching defect would let a stray `BAD_LINE_SHAPE` action row crowd out
    # the broken speaker labels that actually fail the parse: every repair turn
    # would carry the fold-the-stage-direction rule and never mention the shape
    # that mattered, so the model would re-emit it until the ladder exhausted.
    #
    # Aggregating per CLASS rather than per DEFECT is what keeps the repair
    # turn short: ten rows of the same shape teach the model nothing that one
    # row does not, and a wall of near-identical paragraphs is its own failure
    # mode. Each class quotes the FIRST example it saw, with its line number.
    classes: "dict[str, str]" = {}

    def _remember(key: str, note: str) -> None:
        classes.setdefault(key, note)

    for defect in defects:
        if defect.code not in _STAGE_DIRECTION_CODES:
            continue
        detail = str(defect.detail).strip()
        where = (" (reported at line %d)" % defect.line_no
                 if defect.line_no is not None else "")

        if defect.code is NewsProParseDefect.UNKNOWN_SPEAKER:
            label = _undecorated_label(detail)
            if label and _resolves_to_cast(label, roster):
                _remember("decorated_cast", (
                    "\nFORMAT REPAIR RULE: a legal cast member was given a "
                    "decorated speaker label. The parser reported the label "
                    f"{detail!r}{where}, which is the character {label!r} "
                    "wearing stray markup. Restore the plain canonical label "
                    f"-- write the row as '{label}: ' followed by the dialogue "
                    "-- and KEEP THE DIALOGUE EXACTLY AS WRITTEN. Do not delete "
                    "this line, do not merge it into a neighbouring line, and "
                    "do not rename the character. A speaker label carries no "
                    "asterisks, parentheses or brackets."
                ))
                continue
            if not label:
                # An UNDECORATED label the roster could not place. Naming the
                # legal labels is safe, specific advice; telling it to fold
                # the row away would lose a real character's line, which is
                # the mistake this function has always refused to make.
                _remember("unknown_label", (
                    "\nFORMAT REPAIR RULE: the speaker label "
                    f"{detail!r}{where} is not one of this episode's "
                    "characters. Use one of these EXACT labels and no others: "
                    + "; ".join([ANNOUNCER_NAME] + list(roster.cast_names))
                    + ". If that row is this episode's own character speaking, "
                    "rewrite the label to the exact form above and KEEP THE "
                    "DIALOGUE EXACTLY AS WRITTEN. Do not delete the line and "
                    "do not invent a character who is not listed."
                ))
                continue
            evidence = (f"The parser reported the illegal speaker label "
                        f"{detail!r}{where}.")
            _remember("stage_direction", _stage_direction_rule(evidence))
            continue

        if not detail.startswith(_STAGE_DIRECTION_PREFIXES):
            # A BARE SCENE HEADER GETS ITS OWN NOTE, NOT THIS ONE (found by
            # QA on 2026-08-24, PBUG-20260824-02). "SCENE 1:" with nothing
            # after the colon opens with a letter, so without this guard it
            # falls into the unlabelled-row branch below and gets told to
            # "fold what it describes into the nearest labelled line, or
            # drop it" -- directly contradicting _scene_header_repair_note's
            # "keep it and add a setting", in the SAME repair turn. Go silent
            # here and let the dedicated note own this shape.
            if _RE_SCENE_HEADER_BARE.match(detail):
                continue
            # AN UNLABELLED ROW gets its own note. A prose action line that
            # opens with a letter -- "Eli opens his package." -- fails every
            # classifier, raises BAD_LINE_SHAPE, and matches no other branch
            # here, so without this one the ladder would never tell the model
            # that rows like it are illegal.
            _remember("unlabelled_row", (
                "\nFORMAT REPAIR RULE: every nonblank row must begin with a "
                "legal label followed by a colon -- TITLE, MUSIC, SCENE, "
                "ANNOUNCER, a cast label, CODA or END. The parser reported "
                f"this unlabelled row: {detail!r}{where}. It is narration or "
                "an action beat with no speaker, and nobody can perform it. "
                "Either fold what it describes into the nearest labelled "
                "spoken line as natural words, or drop it. Do not return it "
                "as its own row."
            ))
            continue
        evidence = (f"The parser reported this malformed line, which may be "
                    f"truncated: {detail!r}{where}.")
        _remember("stage_direction", _stage_direction_rule(evidence))

    if not classes:
        return ""
    # Stable order so a repair turn reads the same way every time.
    order = ("decorated_cast", "unknown_label", "unlabelled_row",
             "stage_direction")
    return "".join(classes[k] for k in order if k in classes) + (
        "\nReturn no explanation, markdown, or repair commentary.")


def _stage_direction_rule(evidence: str) -> str:
    """The standalone-stage-direction rule, with its own quoted evidence."""
    return (
            "\nFORMAT REPAIR RULE: a standalone parenthetical, bracketed "
            "or asterisked row is an illegal stage direction. Do not return "
            "it as its own line, and do not use it as a SPEAKER LABEL -- a "
            "row describing a sound or an action is not a character, and "
            "only the cast and the announcer can speak. "
            "Preserve a necessary event only by folding it into the "
            "nearest legal labelled spoken line as natural words, or omit "
            "it when nonessential. Every nonblank row must begin with a "
            "legal label; do not invent an unlabeled narration row."
            f"\n{evidence} It must not appear as a standalone output row."
    )
# NO WORKED EXAMPLE IN THAT RULE, ON PURPOSE: the string is RETURNED INTO THE
# WRITER'S PROMPT, so a concrete, copyable example of a token nothing
# downstream can render (this pipeline has no sound effects) would hand a
# small local model what it must not produce -- the self-defeating shape Bug
# Bible 12.132 warns about. `evidence` quotes the model's OWN offending row
# with its line number, which teaches the shape better than an invented one.


#: The skeleton breaks that mean "the story frame closed and then more drama
#: arrived". Matched on the DETAIL text because `skeleton()` details are
#: descriptive English sentences rather than typed codes -- the same reason
#: `SKELETON_BREAK` is deliberately absent from `_STAGE_DIRECTION_CODES`.
_FRAME_ORDER_MARKERS = (
    "after the last scene",
    "after the announcer outro began",
)

#: The OPPOSITE frame fault, and it gets its own note on purpose. Here the
#: drama is intact and an ANNOUNCER sign-off sits BELOW the CODA, so the fix is
#: to move that row UP. It used to share `_FRAME_ORDER_MARKERS`, whose note
#: says "move the ANNOUNCER outro down" -- the wrong direction for this
#: defect. On 2026-10-28 (PBUG-20261028-01) the 8 GB writer obeyed it on every
#: rung and the last two drafts came back identical with the sign-off still
#: last.
_POST_CODA_ANNOUNCER_MARKER = "ANNOUNCER line after the CODA"


def _frame_order_repair_note(defects) -> str:
    """Tell the model its ANNOUNCER outro closed the show too early.

    THE DEFECT THIS CLOSES, and it had NO note at all before 2026-08-24. The
    ANNOUNCER is the show's frame: the first ANNOUNCER row after the scenes
    begin ENDS the drama. A model that uses the announcer as a mid-scene
    narrator therefore closes the episode by accident, and every character
    line it writes afterwards raises "character line (X) after the last
    scene". Four of those sat in the leg that died on 2026-08-24, and the
    repair turns never mentioned the frame once -- so the model had no way to
    know the announcer row was the problem rather than the dialogue.

    Self-silencing, like every other note here: absent defect, empty string.
    """
    hits = [d for d in defects
            if d.code is NewsProParseDefect.SKELETON_BREAK
            and any(m in str(d.detail) for m in _FRAME_ORDER_MARKERS)]
    if not hits:
        return ""
    where = (" (reported at line %d)" % hits[0].line_no
             if hits[0].line_no is not None else "")
    return (
        "\nFORMAT REPAIR RULE: the ANNOUNCER is the show's frame, not a "
        "narrator inside the story. The ANNOUNCER speaks in the opening "
        "introduction and again in the closing outro, and NOWHERE ELSE -- the "
        "first ANNOUNCER row after SCENE 1 begins ends the drama, so every "
        f"character line after it is out of the show. The parser reported "
        f"{str(hits[0].detail)!r}{where}"
        + (f", and {len(hits)} rows in total landed outside the frame."
           if len(hits) > 1 else ".")
        + " Keep every one of those lines: move them back inside their scene "
        "and move the ANNOUNCER outro down so it comes after all the drama. "
        "The closing order is: last scene, ANNOUNCER outro, CODA, closing "
        "MUSIC, END. If the announcer row was describing something happening "
        "in the scene, give that description to a character instead."
        "\nReturn no explanation, markdown, or repair commentary."
    )


def _post_coda_announcer_repair_note(defects) -> str:
    """Tell the model its ANNOUNCER spoke after the CODA, and which way to move it.

    Nothing spoken follows the CODA: the producer appends the factual close
    right after it, so a sign-off below the CODA has nowhere to go. The row is
    kept and moved UP into the outro. Self-silencing: absent defect, empty
    string.
    """
    hits = [d for d in defects
            if d.code is NewsProParseDefect.SKELETON_BREAK
            and _POST_CODA_ANNOUNCER_MARKER in str(d.detail)]
    if not hits:
        return ""
    where = ", ".join(str(d.line_no) for d in hits if d.line_no is not None)
    return (
        "\nFORMAT REPAIR RULE: the CODA is the last spoken row you write. "
        "An ANNOUNCER row came after the CODA"
        + (f" (line {where})" if where else "")
        + ". Keep its words, but move that ANNOUNCER row UP so it sits with "
        "the ANNOUNCER outro, above the CODA. After the CODA write only the "
        "closing MUSIC row and then END. The closing order is: last scene, "
        "ANNOUNCER outro, CODA, closing MUSIC, END."
        "\nReturn no explanation, markdown, or repair commentary."
    )


#: The four forms the parser accepts, quoted exactly as it will read them.
#: Sourced from `_otr_scifi_news_pro_markup._RE_END`'s grammar rather than restated by
#: hand -- a diagnostic that drifts from its validator teaches the model the
#: wrong target, which is worse than saying nothing.
_END_ACCEPTED_FORMS = ("END", "END.", "[END]", "[END.]")


def _end_delimiter_repair_note(defects) -> str:
    """Tell the repair rung the SHAPE it must produce, not just the offence.

    THE DEFECT (PBUG-20260815-03). The ladder burned all four rungs re-emitting
    a bare ``END`` while the parser demanded ``END.``. The plumbing was fine --
    each rung really did carry the rejected draft plus its defect list forward.
    What it carried was useless: ``BAD_LINE_SHAPE`` and ``MISSING_END`` describe
    what is WRONG and never once state the one-character fix that would satisfy
    them. A model cannot infer "add a period" from "your line's shape is bad"
    and "the terminal marker is missing" -- those are two symptoms of one
    omission, not two facts to reason from.

    So this note names the accepted literals. Where the accepted set is small
    and fixed, showing the strings beats describing the pattern.

    ITS OWN HELPER, not an extra branch on
    `_standalone_stage_direction_repair_note`. That one answers a different
    question (a stage direction wearing a speaker label) from different defect
    data, and folding two unrelated diagnoses into one function is how the next
    reader learns the wrong rule for their defect.

    Returns "" when no END-shaped defect is present, so an unrelated repair turn
    is not handed a lecture about a delimiter it got right.
    """
    # Read the REAL record: `ParseDefect.code` is a `NewsProParseDefect` enum,
    # not a string. An earlier cut compared `str(code)` to "MISSING_END" --
    # which never matches, because str() of that enum is
    # "NewsProParseDefect.MISSING_END". It would have shipped as a helper that
    # could not fire, with a green unit suite behind it, because the test stub
    # invented a `.kind` attribute production never sets.
    missing_end = False
    end_shaped_bad_line = False
    for defect in defects or ():
        code = getattr(defect, "code", None)
        if code is NewsProParseDefect.MISSING_END:
            missing_end = True
        elif code is NewsProParseDefect.BAD_LINE_SHAPE:
            # The bare `END` the model wrote arrives here as the defect detail.
            if "END" in str(getattr(defect, "detail", "") or "").upper():
                end_shaped_bad_line = True
    if not (missing_end or end_shaped_bad_line):
        return ""
    forms = ", ".join("'%s'" % f for f in _END_ACCEPTED_FORMS)
    return (
        "\nFORMAT REPAIR RULE -- THE TERMINAL MARKER. The script must end with "
        f"a line that is EXACTLY one of these, and nothing else: {forms}. "
        "The marker sits alone on the final line with no trailing words and no "
        "unpaired bracket -- 'END' followed by anything else, '[END' without "
        "its closing bracket, and 'END]' without its opening one are all "
        "rejected. Emit the marker once, as the last line of the episode."
    )


#: A bare scene header with nothing after the colon -- the exact shape that
#: falls through every classifier (`_RE_SCENE` demands `(.+)$` after the
#: colon) and lands as `BAD_LINE_SHAPE` carrying the line itself.
_RE_SCENE_HEADER_BARE = re.compile(r"^SCENE\s+\d{1,2}:$", re.IGNORECASE)


def _scene_header_repair_note(defects) -> str:
    """Tell the repair rung a SCENE line needs a setting, not just that it's wrong.

    THE DEFECT (PBUG-20260824-02, found by the fast-iteration scifi_news_pro
    rate measurement). `SCENE 1:` with nothing after the colon raises
    `BAD_LINE_SHAPE` -- the grammar requires a setting description on the same
    line. Because `on_scene` never fires, every character line that follows
    reads as "before SCENE 1", cascading into a wall of SKELETON_BREAKs that
    salvage cannot recover (no scene ever opened, so no scene can hold a
    line) -- one leg died this way with 12 defects from one missing clause.

    SAME SHAPE as the bare-END bug (PBUG-20260815-03): the defect list says
    WHAT is wrong (bad shape) and never once states the fix, so a retry with
    only the generic instruction just repeats the omission -- confirmed live,
    the second attempt in the leg that found this reproduced nearly the same
    defect list. Unlike END, THIS IS NOT A GRAMMAR WIDENING. A scene's
    setting is real content -- it lands in `scenes[].setting` and feeds shot
    direction -- so the fix teaches the model to WRITE one, not accepts its
    absence.

    Detected on the RAW defect text, like `_end_delimiter_repair_note`.
    Self-silencing: absent defect, empty string.
    """
    hit = any(
        getattr(d, "code", None) is NewsProParseDefect.BAD_LINE_SHAPE
        and _RE_SCENE_HEADER_BARE.match(
            str(getattr(d, "detail", "") or "").strip())
        for d in (defects or ())
    )
    if not hit:
        return ""
    return (
        "\nFORMAT REPAIR RULE -- SCENE HEADERS NEED A SETTING. A line reading "
        "only 'SCENE <n>:' with nothing after the colon is rejected. Every "
        "SCENE line must carry a short concrete setting on the SAME line, "
        "right after the colon -- for example 'SCENE 1: a potting shed, "
        "before dawn'. Add a few words of setting to every SCENE line that "
        "is missing one; keep every other line exactly as it already is."
    )


#: A reply holds a script when it has at least a title or a scene heading.
_SCRIPT_ROW_RE = re.compile(
    r"^[\W_]*(?:TITLE(?![a-z])|SCENE\s+\d)", re.IGNORECASE | re.MULTILINE)


def _silent_cast_repair_note(defects) -> str:
    """Ask for the missing lines of a cast member who never speaks.

    The request says to keep every valid row, and nothing in the draft is wrong but
    what it lacks: without this Qwen4 returned the same script word for word."""
    silent = [d.detail for d in defects
              if d.code is NewsProParseDefect.CAST_MEMBER_SILENT]
    if not silent or len(silent) != len(defects):
        return ""       # silent only because their rows fell outside the show
    return (
        f"\nREPAIR RULE: {', '.join(silent)} never speaks in this draft, and every "
        "cast member must. Give each of them at least two spoken rows of their own, "
        "where the story needs them, inside a scene. Every other row stays."
    )


#: Characters per token for English prose, which tokenizes near 4.0 on the
#: models this pipeline runs. The three factors below MULTIPLY, so stacking
#: a pessimistic value here on top of two safety margins is not caution --
#: it compounds into dropping drafts that fit comfortably. The first version
#: did exactly that and lost the ceiling-length episodes the guard exists
#: for. Sanity-checked at the structural ceiling: even if real tokenization
#: were 3.5, a 1520-word draft plus its prompt and reply still fits 8192.
_CHARS_PER_TOKEN = 4.0

#: Headroom on the estimated reply. The corrected episode is about the same
#: length as the draft being corrected, plus slack for a model that expands
#: slightly while repairing.
_REPAIR_REPLY_MARGIN = 1.15

#: Safety margin on the whole turn, covering the system prompt, the defect list
#: and tokenizer variance -- none of which are measured here.
_REPAIR_TURN_HEADROOM = 1.10


def _draft_fits_repair_turn(base_user: str, draft: str,
                            system: str = "", *,
                            cap: "int | None" = None) -> bool:
    """Whether the rejected draft can ride along without crowding the reply.

    Budgets the WHOLE TURN -- prompt plus the reply the model still has to
    write -- rather than allowing the prompt a flat fraction of the window.

    A FLAT FRACTION OF THE WINDOW WOULD BE WRONG. A flat 55% of an 8192-token
    window at a pessimistic 3 chars/token is ~13.5k characters for base_user
    + draft, and a full-length episode blows straight through that: a maxed
    3600-char digest gives a ~6.1k-char `base_user`, and a 1520-word draft (the
    documented structural ceiling) is ~9.2k characters -- 15.3k together. The
    guard would then drop the draft for exactly the full-length episodes it
    exists to serve, silently restoring the cold-regeneration bug it was
    written to prevent.

    Approximate by design: an exact tokenizer count would bind this to one
    provider's tokenizer, and the decision only has to be SAFE. The asymmetry
    still holds -- "no" costs one cold repair turn, "yes" when it does not fit
    truncates the prompt -- which is what the margins are for.

    WHAT IT STILL DOES NOT COUNT, said plainly so the next reader does not
    mistake this for an exact fit check: the repair NOTES. `extra_user` is
    assembled AFTER this call from the defects this attempt produced, and those
    notes plus the rendered defect list are not in the arithmetic below -- a few
    hundred characters, well under a hundred tokens, against the ~700 tokens
    `_REPAIR_TURN_HEADROOM` reserves on a full-length turn. Passing the
    transport's real window corrects the CAPACITY side of a heuristic; it does
    not make the estimate exact. The transport's own refusal, and the ladder's
    recovery from it, remain the backstop.
    """
    if not draft:
        return False
    # THE TRANSPORT'S OWN WINDOW FIRST (2026-09-11).
    #
    # `cap` is the number resolved by the transport that will actually receive
    # this turn: the provider's advertised
    # `context_window` on OpenRouter, the tokenizer/config value locally. A
    # single flat constant is right for none of them, and it is wrong in BOTH
    # directions -- it is VRAM-shaped, so it understates a large remote window
    # (dropping drafts that would have fitted, silently reverting this lane to
    # the cold regeneration the repair turn exists to avoid) and it can
    # overstate a small local one.
    #
    # 0 or None means the caller had no answer, NOT that there is no room. That
    # case falls through to the flat cap below, which is read lazily with a
    # floor: the catalog owns that number and honours OTR_HARD_VRAM_CONTEXT_LIMIT
    # for bigger hardware; a module-level import here would add an import-order
    # dependency for a heuristic, and a missing catalog must not be able to
    # break script generation.
    try:
        window = int(cap or 0)
    except (TypeError, ValueError):
        # The contract is "an int or None", and the ladder normalizes before it
        # calls. But this is a heuristic whose worst honest answer costs one
        # cold repair turn, so a caller that hands it something unreadable gets
        # the flat estimate, not an exception out of the middle of authoring.
        window = 0
    if window <= 0:
        window = 8192
        try:
            from . import _otr_model_catalog as _catalog

            window = int(_catalog.HARD_VRAM_CONTEXT_LIMIT) or window
        except Exception:                   # pragma: no cover -- flat/test load
            try:
                import _otr_model_catalog as _catalog  # type: ignore

                window = int(_catalog.HARD_VRAM_CONTEXT_LIMIT) or window
            except Exception:
                pass
    # COUNT THE WHOLE TURN, INCLUDING WHAT THE OTHER FIXES ADDED.
    #
    # This counted only `base_user + draft`, and that was already wrong by the
    # time it shipped: the one-shot FORMAT EXAMPLE is injected as its own
    # user+assistant pair on EVERY call, and the system prompt rides along too.
    # Neither was in the arithmetic. So the fix that shows the model the grammar
    # silently ate part of the budget the fix that shows it the draft depends
    # on -- and this guard's failure mode is to drop the draft, i.e. to revert
    # the repair loop to cold regeneration without saying so.
    #
    # Both are now counted. `_FABLE2_FORMAT_EXAMPLE` is the real string rather
    # than an estimate, and the system prompt is passed in.
    overhead = len(_FABLE2_FORMAT_EXAMPLE) + len(system or "")
    prompt_tokens = (len(base_user) + len(draft) + overhead) / _CHARS_PER_TOKEN
    reply_tokens = (len(draft) / _CHARS_PER_TOKEN) * _REPAIR_REPLY_MARGIN
    needed = (prompt_tokens + reply_tokens) * _REPAIR_TURN_HEADROOM
    return needed <= window


def _run_markup_ladder(
    creative_fn,
    *,
    pass_id: Literal["script"],
    system: str,
    base_user: str,
    envelope: SceneEnvelope,
    cast_names: "list[str]",
    initial_temperature: float,
    format_example: "str | None" = None,
    extra_aliases: "dict[str, list[str]] | None" = None,
    context_cap_fn: "Callable[[], int] | None" = None,
) -> "tuple[str, ParsedScript, dict]":
    """Return the first structurally clean whole-play parse.

    Every attempt receives the provider's full remaining output capacity.
    Malformed markup may consume another rung; authored prose, punctuation,
    casing, and word count never do.
    """
    del envelope
    temps = _MARKUP_LADDER_TEMPS(initial_temperature)
    defects_by_attempt: "list[list[str]]" = []
    traces: "list[PassAttemptTrace]" = []
    extra_user: "str | None" = None
    last_defect_text = ""
    #: The draft the NEXT attempt has to repair. Empty until an attempt is
    #: rejected, and reset to "" whenever the draft could not be carried.
    rejected_draft = ""
    #: Every rejected draft with its attempt, for the salvage rung below. Held
    #: separately from `rejected_draft`, which is cleared when a draft will
    #: not fit the repair turn -- salvage re-reads text, so it does not care
    #: about the prompt budget that cleared it.
    drafts: "list[tuple[int, str]]" = []
    cold_regenerations = 0
    last_temp: "float | None" = None
    #: The transport's real context window, resolved AT MOST ONCE and only if a
    #: draft is actually offered for repair. Resolving it up front would acquire
    #: the slot before the ladder needs it, which on a swapped slot is a model
    #: load and a recorded transition -- paid for a number the happy path (a
    #: clean first parse) never reads. None = not yet asked.
    resolved_context_cap: "int | None" = None

    for temp in temps:
        attempt = len(traces) + 1
        # A REPAIR TURN CARRIES THE DRAFT IT IS REPAIRING (r1 2026-08-12).
        #
        # It did not, and that was the defect. The retry said "Keep the same
        # story, cast, events, and wording wherever the format is already
        # valid" -- to a model that had never been shown the text. Every
        # attempt after the first was a COLD REGENERATION carrying a list of
        # complaints about an invisible draft, which is why four attempts
        # produced four DIFFERENT malformed shapes instead of converging on one
        # repaired script, and why a precisely-worded repair rule
        # (PBUG-20260812-03) bought so little: it named the offending row to a
        # model that then had to rewrite the whole play from nothing.
        #
        # `_MARKUP_LADDER_TEMPS` is the proof this was never intended: it
        # decays to 0.30 and its own docstring calls that rung "repeats 0.30
        # WITH THE DEFECT QUOTE". The temperature was lowered toward
        # determinism FOR a repair context the code never supplied.
        #
        # AND IT CARRIES IT AS THE MODEL'S OWN TURN (2026-12-31). The draft used to
        # be quoted inside one long user message that began with the whole
        # assignment again. Qwen4 read that as a stranger's text: it argued with the
        # request, or refused it ("I cannot discuss that"), a script it had written
        # itself a moment before. As a conversation -- the assignment, its answer,
        # what is wrong with it -- it repairs.
        carries_draft = bool(extra_user and rejected_draft)
        if carries_draft:
            turns = [
                {"role": "user", "content": base_user},
                {"role": "assistant", "content": rejected_draft},
                {"role": "user", "content": extra_user},
            ]
        else:
            turns = [{
                "role": "user",
                "content": f"{base_user}\n\n{extra_user}" if extra_user else base_user,
            }]
        # TEMPERATURE DECAYS ONLY WHEN THE DRAFT ACTUALLY WENT WITH IT.
        # Near-deterministic sampling is right for surgical repair and wrong
        # for regeneration: a cold rung at 0.30 re-derives the same wrong
        # structure it just produced.
        #
        # HOLD THE PREVIOUS RUNG, DO NOT RESET TO THE OPENING TEMPERATURE.
        # With the draft dropped on attempt 2, resetting would make the real
        # sequence 0.75, 0.49, 0.75, 0.30 -- a RISE, breaking
        # `_MARKUP_LADDER_TEMPS`'s documented invariant ("the markup ladder
        # NEVER raises temperature") and putting the last-chance attempt at
        # full exploration instead of the narrowed rung the ladder's whole
        # "depth, not temperature" design calls for.
        # Holding gives 0.75, 0.49, 0.49, 0.30: still non-increasing, and still
        # away from the near-deterministic rung that a cold retry must avoid.
        if attempt > 1 and not carries_draft and last_temp is not None:
            temp = max(temp, last_temp)
            cold_regenerations += 1
        last_temp = temp

        opening = [{"role": "system", "content": system}]
        if format_example is not None:
            opening += [
                {
                    "role": "user",
                    "content": (
                        "Before the real assignment: show the exact output "
                        "FORMAT once, as a tiny example episode on any subject "
                        "at all. It is a FORMAT sample only -- the assignment "
                        "that follows will have its own title, its own cast and "
                        "its own subject, and you must not carry this example's "
                        "characters, setting or story into it."
                    ),
                },
                {"role": "assistant", "content": format_example},
            ]
        messages = ProviderCapacityMessages(opening + turns)
        # LLM slot: creative -- whole-play markup authoring/repair.
        #
        # THE CARRIED DRAFT CAN OVERFLOW THE PROMPT, AND THAT USED TO CRASH THE
        # EPISODE. `_draft_fits_repair_turn` PREDICTS whether the draft fits,
        # using a chars/4 estimate against a flat VRAM-shaped cap. When that
        # estimate is wrong in the generous direction the draft rides anyway and
        # the transport refuses at the door -- `PromptContextOverflowError`,
        # phase `prompt_no_room`, raised BEFORE any tokens are spent. Nothing in
        # this module caught it, so it left the ladder, left the node, and
        # surfaced as a failed prompt with nothing in obs.
        #
        # The remedy is the one the ladder ALREADY performs when the prediction
        # says no: drop the draft and go on without it. Doing it here simply
        # lets the transport's verdict correct the estimate's.
        #
        # WHY THIS IS NOT A BANNED RE-ROLL. `prompt_no_room` is deliberately
        # absent from `REROLLABLE_PHASES` forever, because "the arithmetic that
        # refused it is deterministic and re-derives the identical refusal".
        # That is true of the SAME prompt. This does not resend the same prompt:
        # it removes the draft first, so the arithmetic is being asked a
        # different question. Exactly once, and only when there was a draft to
        # remove -- a bare prompt that does not fit will not fit on a retry, so
        # that case still raises.
        #
        # Scope is deliberately narrow: only phase `prompt_no_room`. A
        # `GenerationDegeneracyError` SUBCLASSES this exception but means the
        # transport halted a decode that stopped steering -- a different
        # condition, and not this guard's to swallow. It re-raises.
        try:
            # LLM slot: creative -- whole-play markup authoring/repair.
            raw = creative_fn(
                messages,
                temperature=temp,
                max_new_tokens=None,
            )
        except PromptContextOverflowError as exc:
            if (getattr(exc, "phase", None) != CAPACITY_PHASE_PROMPT_NO_ROOM
                    or not carries_draft):
                raise
            # ONE CALL PER RUNG. The first version of this guard retried in
            # place -- a second creative_fn call inside the same iteration --
            # and that was wrong for a reason the ladder enforces two layers
            # up: `_counting` (:539) increments per INVOCATION, and the runner
            # asserts `box["calls"] == len(attempt_trace)`, raising
            # NewsProScriptError("P3 attempt/call count drift") on any
            # mismatch. Two calls against one trace row is exactly that drift,
            # so the in-place retry turned one crash into a different, later
            # crash. The trace cannot absorb the extra row either:
            # PassAttemptTrace.outcome is Literal["parse_rejected","accepted"]
            # and __post_init__ refuses anything else, while
            # _validate_attempt_sequence requires attempts contiguous from 1.
            #
            # So the overflow CONSUMES its rung, which is also the honest
            # accounting -- the call was invoked and counted, even though the
            # transport refused before spending a token. Drop the draft, record
            # the attempt, and let the next rung run cold.
            #
            # `defects_by_attempt` and `last_defect_text` are deliberately NOT
            # touched: the draft's actual defects are unchanged and still owed
            # to the next prompt, and inventing a new defect string here would
            # put authored text into the prompt, which is forbidden.
            log.warning(
                "[SciFiNewsPro] attempt %d: the carried draft overflowed the "
                "prompt (%s). Dropping the draft; the next rung regenerates "
                "cold -- the repair-turn fit estimate was too generous.",
                attempt, exc,
            )
            rejected_draft = ""
            # DELIBERATELY NOT `cold_regenerations += 1` HERE (2026-09-11, found
            # by the finished-diff review of the cap change). Dropping the draft
            # does not PERFORM a cold regeneration -- it arranges for the next
            # rung to be one, and that rung counts itself at the top of the loop
            # (`attempt > 1 and not carries_draft`). Counting here as well counted
            # every overflow twice, and an overflow on the FINAL rung counted a
            # cold attempt that never ran at all. The guard's own test asserted
            # `>= 1`, which cannot tell one from two; it now asserts the exact
            # number. A budget guard whose activations are miscounted is only
            # marginally better than one whose activations are invisible.
            traces.append(PassAttemptTrace(
                attempt=attempt,
                temperature=float(temp),
                outcome="parse_rejected",
            ))
            continue
        raw = _strip_conversational_wrapper(raw)
        parsed, defects = parse_scifi_news_pro_markup(
            raw, cast_names, extra_aliases)
        if parsed is not None:
            traces.append(PassAttemptTrace(
                attempt=attempt,
                temperature=float(temp),
                outcome="accepted",
                selected=True,
                character_words=parsed.character_word_count,
                scene_character_words=_scene_character_word_counts(parsed),
            ))
            trace_tuple = tuple(traces)
            _validate_attempt_sequence(pass_id, trace_tuple)
            return raw, parsed, {
                "defects_by_attempt": defects_by_attempt,
                "structural_retries": len(traces) - 1,
                "attempts": len(traces),
                "output_budget_mode": "provider_capacity",
                "requested_max_new_tokens": None,
                "attempt_trace": trace_tuple,
                # How many retries had to regenerate COLD because the
                # rejected draft did not fit the repair turn. Was declared
                # and incremented but never read -- and a comment claimed
                # it reached the trace, which nothing did. A budget guard
                # whose activations are invisible is a silent revert to the
                # cold-regeneration bug.
                "cold_regenerations": cold_regenerations,
            }

        defect_rows = tuple(str(defect) for defect in defects)
        rendered = render_defects(defects)
        traces.append(PassAttemptTrace(
            attempt=attempt,
            temperature=float(temp),
            outcome="parse_rejected",
            parse_defects=defect_rows,
        ))
        defects_by_attempt.append(list(defect_rows))
        if not _SCRIPT_ROW_RE.search(raw):
            # NOT A DRAFT: the writer talked, asked or refused instead of writing.
            # There is nothing in it to repair, and the same request would get the
            # same answer, so the next attempt starts from the plain assignment.
            # The drafts so far stay for the salvage.
            log.warning(
                "[scifi_news_pro] attempt %d brought no script but %r; the next "
                "attempt starts afresh", attempt, " ".join(raw.split())[:160])
            last_defect_text = last_defect_text or rendered
            rejected_draft, extra_user = "", None
            continue
        drafts.append((attempt, raw))
        last_defect_text = rendered
        # Carry this draft into the next turn -- unless it will not fit. The
        # budget check is deliberate rather than assumed: a 45-word episode's
        # draft is small, but this ladder also serves full-length episodes, and
        # silently overflowing the window would trade a diagnosable format
        # failure for a truncated prompt. When it does not fit we say so in the
        # diagnostics and fall back to regeneration WITHOUT decaying the
        # temperature.
        if resolved_context_cap is None:
            # A CAP WE CANNOT READ IS NOT A CRASH. This whole predicate is a
            # heuristic whose "no" costs one cold repair turn; letting a
            # resolver's failure escape would trade that for a dead episode,
            # which is the exact shape of the bug the overflow guard just above
            # was written to close.
            resolved_context_cap = 0
            if context_cap_fn is not None:
                try:
                    resolved_context_cap = max(0, int(context_cap_fn() or 0))
                except Exception:           # noqa: BLE001 -- heuristic only
                    resolved_context_cap = 0
        rejected_draft = (
            raw if _draft_fits_repair_turn(
                base_user, raw, system, cap=resolved_context_cap)
            else "")
        extra_user = (
            "Repair only the malformed FORMAT defects below. Return the "
            "complete episode from TITLE through END as plain text. Keep "
            "the same story, cast, events, and wording wherever the format "
            "is already valid. Do not repeat a rejected malformed row."
            # The NOTE reads typed defects; `defect_rows` stays a string tuple
            # because `PassAttemptTrace.parse_defects` enforces exactly that.
            + _standalone_stage_direction_repair_note(
                defects, cast_names=cast_names)
            # The required SHAPE, not only the offence. Every note is
            # self-silencing when its defect is absent, so a repair turn
            # carries exactly the rules its own defects call for.
            + _end_delimiter_repair_note(defects)
            + _frame_order_repair_note(defects)
            + _post_coda_announcer_repair_note(defects)
            + _scene_header_repair_note(defects)
            + _silent_cast_repair_note(defects)
            + "\n" + rendered
        )

    # ---- LAST RUNG: SALVAGE, so the lane delivers instead of refusing ------
    #
    # OPERATOR, 2026-08-24: "accepts sometimes a wrong name populated but
    # shouldn't kill the whole episode." Everything above is the honest
    # attempt to get it RIGHT -- four calls, each taught what it actually got
    # wrong. This runs only when all of them are spent, and the real choice
    # left is a slightly wrong episode or no episode at all.
    #
    # THE LAW settles which: an audit may improve a story, it may NEVER fail
    # one. So every draft is re-read in salvage mode and the one that loses the
    # least is used: not a stub with under half the words of the longest, then the
    # fewest rows lost, the fewest moved, the latest (before 2026-12-31 only the LAST
    # was read, and an episode died with a nearly perfect first draft) -- unplaceable
    # speakers are adopted as real characters, unlabelled rows that nobody
    # could perform are dropped, and a mid-scene ANNOUNCER stops closing the
    # show early. Every one of those decisions is recorded on the artifact
    # (`adopted_speakers`, `dropped_rows`, `normalizations`) so a salvaged
    # episode is never mistaken for a clean one.
    #
    # SALVAGE IS NOT A SHIM AND IT DOES NOT WEAKEN THE GATE: `salvage=False`
    # on every attempt above, so nothing about the honest path moved. It also
    # still refuses a draft with no drama in it -- see the parser's own
    # "salvage cannot proceed" guard.
    readings = [
        (attempt, raw, *parse_scifi_news_pro_markup(
            raw, cast_names, extra_aliases, salvage=True))
        for attempt, raw in drafts
    ]
    usable = [row for row in readings if row[2] is not None]
    if usable:
        most_words = max(row[2].character_word_count for row in usable)
        attempt, raw, salvaged, _none = min(usable, key=lambda row: (
            2 * row[2].character_word_count < most_words,
            len(row[2].adopted_speakers) + len(row[2].dropped_rows),
            len(row[2].speaker_resolutions),
            -row[0]))
        # That attempt's row is REWRITTEN rather than a new row appended: no
        # fifth LLM call happened, and `PassAttemptTrace` documents real
        # calls. It keeps its `parse_defects`, so the receipt still shows
        # exactly what had to be salvaged over.
        traces[attempt - 1] = replace(
            traces[attempt - 1],
            outcome="accepted",
            selected=True,
            character_words=salvaged.character_word_count,
            scene_character_words=_scene_character_word_counts(salvaged),
        )
        trace_tuple = tuple(traces)
        _validate_attempt_sequence(pass_id, trace_tuple)
        return raw, salvaged, {
            "defects_by_attempt": defects_by_attempt,
            "structural_retries": len(traces) - 1,
            "attempts": len(traces),
            "output_budget_mode": "provider_capacity",
            "requested_max_new_tokens": None,
            "attempt_trace": trace_tuple,
            "cold_regenerations": cold_regenerations,
            "salvaged": True,
            "salvage_adopted_speakers": list(salvaged.adopted_speakers),
            "salvage_dropped_rows": list(salvaged.dropped_rows),
        }
    if readings:
        # Salvage could not find an episode in any of them. Say so, with both
        # defect lists, rather than reporting only the honest one.
        last_defect_text = (
            f"{last_defect_text}\nsalvage also refused:\n"
            f"{render_defects(readings[-1][3])}")

    raise NewsProScriptError(
        pass_id,
        f"markup ladder exhausted; last defects:\n{last_defect_text}",
        len(traces),
    )


#: One valid episode, shown to the model as its own prior output.
#:
#: THE GRAMMAR IS DEMONSTRATED, NOT ONLY DESCRIBED. `_run_markup_ladder`
#: builds a one-shot user/assistant turn from this example: showing one
#: conversion is worth more than any rule sentence, because the failing legs
#: were structural-compliance failures rather than instruction-following
#: failures.
#:
#: DELIBERATELY A DIFFERENT DOMAIN. A sci-fi example beside a sci-fi assignment
#: invites the model to lift the example's cast or premise, which would be a
#: FIDELITY defect worse than the format error it fixes. A gardening programme
#: cannot be mistaken for the assignment.
#:
#: THE SECOND SCENE IS THE WHOLE POINT. It shows the conversion the failing legs
#: kept getting wrong -- an event that a screenplay would narrate ("she crosses
#: to the window") carried instead by somebody SAYING it. Radio has no camera:
#: anything the audience must know is spoken or scored.
#: THE MUSIC ROWS NAME NO INSTRUMENT, and that is deliberate. This block is
#: injected as the GOLD FORMAT on every script call, and this lane AUTHORS its
#: own music rows -- so an example naming "a slow fiddle" teaches a string
#: register while the user turn tells the writer the show is Detroit techno:
#: the writer answers "Tense strings, pulsating rhythm" over a TR-909 palette,
#: and the engine resolves that contradiction toward the strings.
#:
#: Naming the show's OWN genre here instead would be worse, not better: the
#: example is a gardening programme precisely so its content cannot be lifted,
#: and a gardening show scored with a 909 is incoherent. So the rows teach the
#: SHAPE of a music cue -- a theme, up and under; the theme returns, and out --
#: and say nothing about what plays it. The genre reaches the writer through
#: `_music_brief_line()` in the user turn, which is where it belongs.
_FABLE2_FORMAT_EXAMPLE = """TITLE: The Frost Warning
MUSIC: the theme, up and under
ANNOUNCER: Tonight, from the allotments: The Frost Warning.
SCENE 1: a potting shed, before dawn
MAUD: You are up early for a woman who hates mornings.
PERCY: The radio said frost. I came to cover the seedlings.
MAUD: Then hand me the fleece and stop apologising to a tray of beans.
SCENE 2: outside, the beds
PERCY: Careful -- you are walking straight through the onion row.
MAUD: I am not, I am walking round it, and you are holding the torch wrong.
PERCY: There. The last row is covered.
ANNOUNCER: The frost came at four, and found nothing to take.
CODA: The beans lived. The argument continued.
MUSIC: the theme returns, and out
END."""


def _pass_script(creative_fn, pack, treatment: Treatment, digest: str,
                 envelope: SceneEnvelope, cast_names: "list[str]",
                 extra_aliases: "dict[str, list[str]] | None" = None,
                 context_cap_fn: "Callable[[], int] | None" = None,
                 language_instruction: str = "",
                 ) -> "tuple[str, ParsedScript, dict]":
    """P3 whole-play markup through the shared observed-attempt ladder."""
    system = _EPLANG.lead_system(
        _seam(pack, "scifi_news_pro_script_system"), language_instruction)
    return _run_markup_ladder(
        creative_fn,
        pass_id="script",
        system=system,
        base_user=_script_user_prompt(
            treatment, digest, envelope, cast_names),
        envelope=envelope,
        cast_names=cast_names,
        initial_temperature=_TEMP["script"],
        format_example=_FABLE2_FORMAT_EXAMPLE,
        extra_aliases=extra_aliases,
        context_cap_fn=context_cap_fn,
    )


def _speakers_in_order(parsed: ParsedScript) -> "list[str]":
    seen: "list[str]" = []
    for scene in parsed.scenes:
        for ln in scene.lines:
            if ln.speaker not in seen:
                seen.append(ln.speaker)
    return seen


def _pool_gender_for_label(label: str) -> str:
    """Our name pool's reading of a SPEAKER LABEL, honorific stripped.

    CAUGHT BY ITS OWN TEST, 2026-08-24, and it is the exact incoherence the
    operator asked to prevent. `gender_of_first_name` classifies "only the
    first whitespace token" by design, so a script label like
    `DR. MICHAEL ELOTWIZ` hands it `DR.` -- not a name, so "unknown" -- and
    MICHAEL was minted FEMALE on the first live-shaped run of the completion
    rung. Script labels routinely carry an honorific; treatment names do not.

    Stripping uses the parser's OWN `_HONORIFICS` set, the same one
    `_proposed_aliases` uses to build short forms, so the two cannot disagree
    about what a title is.

    Still conservative: anything the curated pool does not recognise comes
    back "unknown", and callers must not force a repair on that.
    """
    words = str(label or "").split()
    if len(words) > 1 and words[0].rstrip(".").casefold() in _HONORIFICS:
        words = words[1:]
    return _POOLS.gender_of_first_name(" ".join(words))


def _make_casting_repair(menu: VoiceMenu, speakers: "list[str]"):
    """The ladder's deterministic rung -- see `_make_casting_rungs`."""
    return _make_casting_rungs(menu, speakers)[0]


def _make_casting_settle(menu: VoiceMenu, speakers: "list[str]"):
    """The post-ladder settle -- see `_make_casting_rungs`."""
    return _make_casting_rungs(menu, speakers)[1]


def _make_casting_rungs(menu: VoiceMenu, speakers: "list[str]"):
    """Returns ``(repair, settle)``.

    ``repair`` is the in-ladder deterministic rung documented below.
    ``settle`` runs AFTER the model's attempts are spent (PBUG-20261017-02,
    below `_reconcile_voices`).

    RUNG 2 of two: a hedged gender is answered by the VOICE they picked.

    THE DEFECT (PBUG-20260824-03). `CastVoice.gender` is
    `Literal["male", "female"]` -- there is no third option, because every
    voice in stock is one or the other. A model that will not commit writes a
    hedge instead, and it does not repeat itself: `'both'` once, then `'n/a'`
    (a legal `age_band` value, so it is confusing the two fields) even with
    the targeted repair prompt in place. Left alone, either kills the episode
    after 2 attempts.

    A PROMPT CANNOT FIX THIS. Telling a small local model "commit to one" is
    still asking the question it just declined to answer, and there is always
    another hedge word.

    SO STOP ASKING AND READ IT OFF THE ARTIFACT. The row already carries
    `timbre` -- the menu id the model CHOSE from the voice stock -- and every
    menu entry has a gender. `_make_casting_validator` exists to enforce that
    those two agree, which is the same statement from the other side: in this
    lane the voice IS the gender. So a row whose gender is unusable but whose
    timbre names a real voice is not ambiguous at all; the model answered the
    question when it picked the larynx.

    NO GUESSING, and deliberately no name inference: a four-tier name->gender
    ladder was specced and REFUSED twice (r2 and r3 both NO), so inventing one
    here would resurrect rejected work. If the timbre is missing or unknown
    this returns None and the LLM repair rung runs as before -- fail-closed,
    never a silent coin flip.

    A REPAIR RUNG, NOT A BYPASS: `structured_call` re-validates whatever this
    returns through the schema AND the real `post_validator`, so a row this
    cannot fix still fails loudly.
    """
    by_id = menu.by_id()
    legal = {"male", "female"}

    def _coherent_gender(row: dict, model_gender: str) -> str:
        """GENDER FIRST, FROM OUR OWN POOL -- Bug Bible 10.08.

        Operator, 2026-08-24: *"it has to pull from the pool and pick the
        gender first"*. 10.08 is the law behind that instinct: two correlated
        attributes of one entity drawn by two independent generators are each
        correct in isolation and incoherent together -- the MALIK-HIBBERT-
        voiced-female defect. Its fix is "make one attribute authoritative and
        reconcile the other against it", and its verify demands the repair be
        a true no-op when nothing is wrong.

        WHICH ATTRIBUTE IS AUTHORITATIVE IS LANE-SPECIFIC, and transposing the
        legacy lane naively would corrupt this one. On `media_archive` /
        `original` the cast is named BEFORE the script exists, so
        `_otr_casting` can hold the slot's gender authoritative and SWAP the
        first name from the same-gender pool. Here the cast is derived FROM a
        sealed script: the name is already spoken in dialogue and printed in
        the speaker labels, so renaming a character would desync the ledger
        from its own script. So the authority inverts -- the NAME is fixed,
        our pool CLASSIFIES it, and the voice follows the gender.

        `gender_of_first_name` is the same classifier the legacy lane uses
        (`_otr_casting.py`), not a second copy, and it is deliberately
        conservative: "unknown" for a name outside the curated pool, and
        callers must treat unknown like unisex and never force a repair on a
        name we cannot confidently gender. So this only ever overrides a
        CONFIDENT disagreement.
        """
        name = str(row.get("name") or "")
        # LEMMY IS EXEMPT AND MUST STAY EXEMPT. His identity is pinned from
        # LEMMY_PROFILE -- canonical name, gender, and his own audition-proven
        # Cockney voice, withheld from the menu on a cameo episode. He is the
        # "explicitly named / source-owned entity" 10.08 tells us to exempt;
        # reclassifying the recurring cameo from a name pool would be the one
        # repair that can regress a settled character.
        if _is_lemmy(name):
            return model_gender
        tag = _pool_gender_for_label(name)
        if tag in legal and model_gender in legal and tag != model_gender:
            log.info(
                "[scifi_news_pro] casting gender %r disagrees with the name "
                "pool's reading of %r (%s); the name is sealed in the script, "
                "so the pool wins and the voice follows",
                model_gender, name, tag,
            )
            return tag
        return model_gender

    def _complete_cast(payload: dict) -> bool:
        """THE SAFETY NET. Fill in any speaker the model left uncast.

        Operator: *"I don't want fails."* THE LAW agrees -- an audit may
        improve a story, it may never fail one -- and everything above this is
        the honest attempt to get it right. This runs only when the model has
        still not covered the sealed speaker list, and the real choice left is
        a deterministically-cast episode or no episode at all.

        WHY NOT JUST LOOSEN THE VALIDATOR, which was my instinct and is the
        obvious move: the kibitz r1 panel refuted it and the code agrees.
        `_assign_voices` runs AFTER the retry ladder and raises on a speaker
        it cannot find -- its message literally reads "speaker-set equality
        gate should have caught this" -- and `_assemble` compares the sets
        again. Accepting a subset converts a RETRYABLE validator refusal into
        an unretryable crash one seam later, with the audio work already
        spent. So equality stays exactly as strict; the cast is COMPLETED to
        satisfy it instead.

        GENDER FIRST, FROM OUR OWN POOL (operator, and Bug Bible 10.08).
        A minted row picks its gender before its voice: the name pool
        classifies the label when it can, and only then is a voice of that
        gender taken. Never the reverse, or the row is coherent by luck.

        The rng is ISOLATED and seeded on the speaker's own name -- 10.08 is
        explicit that a repair drawing from the shared sequence reshuffles
        every downstream draw and takes byte-identity with it. Seeding on the
        name also makes the same episode mint the same voice twice running.
        """
        rows = payload.get("cast")
        if not isinstance(rows, list):
            return False
        have = {
            _norm_ws(str(r.get("name") or "")).casefold()
            for r in rows if isinstance(r, dict)
        }
        want = {_norm_ws(s).casefold() for s in speakers}
        missing = [s for s in speakers
                   if _norm_ws(s).casefold() not in have]
        # EXTRAS COUNT TOO, and returning early on `not missing` was a real
        # gap this file's own test caught: the live failure's commonest shape
        # is the model answering with the TREATMENT's people, which can be a
        # pure SUBSTITUTION -- nobody missing once the names differ, just a
        # row naming somebody the sealed script never had. Equality fails
        # either way, so both halves have to be reconciled.
        extras = [r for r in rows
                  if isinstance(r, dict)
                  and _norm_ws(str(r.get("name") or "")).casefold() not in want]
        if not missing and not extras:
            return False
        # COUNT ONLY THE VOICES THAT SURVIVE. Taking `used` from every row
        # including the extras about to be dropped would reserve larynges for
        # characters who are leaving, so on a thin menu the rung could decline
        # a completion it actually had room for -- pushing the episode back
        # into the retry ladder, against this rung's whole purpose.
        keep = [r for r in rows
                if isinstance(r, dict)
                and _norm_ws(str(r.get("name") or "")).casefold() in want]
        used = {str(r.get("timbre") or "") for r in keep}
        for name in missing:
            # LEMMY IS NEVER MINTED HERE. Defence in depth, per the Sonnet QA
            # pass: today `_pass_casting` is only ever handed
            # `casting_speakers`, which already excludes the cameo when he is
            # in play, so this cannot fire -- but his identity is PINNED from
            # LEMMY_PROFILE, and a rung that would deal him a pool voice must
            # refuse rather than rely on an upstream exclusion staying correct
            # forever. `_coherent_gender` already guards the other rung.
            if _is_lemmy(name):
                return False
            # 1. GENDER, from the pool, before any voice is considered.
            tag = _pool_gender_for_label(name)
            if tag not in legal:
                # Not in the curated pool -- 10.08 says never force a repair on
                # a name we cannot confidently gender, so take a stable coin
                # from the ISOLATED rng rather than defaulting to one gender
                # for every unknown name.
                iso = random.Random(f"news_pro_cast_fill:{name}")
                tag = "male" if iso.random() < 0.5 else "female"
            # 2. THEN the voice, of that gender, unused.
            pick = next(
                (e.menu_id for e in menu.entries
                 if str(e.gender) == tag and e.menu_id not in used),
                None,
            )
            if pick is None:
                # Stock exhausted for that gender. Fail closed rather than
                # reuse a larynx: two characters sharing one voice is the
                # invariant `_assign_voices` and `_assert_unique_bark_voices`
                # both exist to protect, and a confusing episode is worse than
                # a retry.
                return False
            used.add(pick)
            rows.append({
                "name": name, "role": "", "appearance": "",
                "gender": tag, "timbre": pick, "register": "",
                "want": "", "pressure": "",
            })
            log.warning(
                "[scifi_news_pro] speaker %r was left uncast by the model; "
                "minted deterministically as %s/%s so the finished episode "
                "ships rather than being discarded", name, tag, pick,
            )
        # Extra rows naming nobody in the sealed script are dropped -- a cast
        # row is not dialogue, so nothing a character said is lost.
        payload["cast"] = [
            r for r in rows
            if isinstance(r, dict)
            and _norm_ws(str(r.get("name") or "")).casefold() in want
        ]
        return True

    def _repair(failed_output: str, error: BaseException):
        # THE COVERAGE FAILURE arrives as a PostValidationError from
        # `_make_casting_validator`, not as a schema error, so it is handled
        # before the ValidationError gate below.
        if not isinstance(error, ValidationError):
            if "script speakers" not in str(error):
                return None
            try:
                payload = _otr_json.normalize_json_keys(json.loads(failed_output))
            except Exception:
                return None
            if not isinstance(payload, dict) or not _complete_cast(payload):
                return None
            try:
                return CastingVoices.model_validate(payload)
            except ValidationError:
                return None
        # Only OUR failure class. A different validation error must reach its
        # own typed repair prompt rather than being swallowed here.
        if not any(
            (row.get("type") == "literal_error"
             and (row.get("loc") or ("",))[-1] == "gender")
            for row in error.errors()
        ):
            return None
        try:
            payload = _otr_json.normalize_json_keys(json.loads(failed_output))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        rows = payload.get("cast")
        if not isinstance(rows, list):
            return None

        repaired = 0
        for row in rows:
            if not isinstance(row, dict):
                return None
            if str(row.get("gender") or "").strip().lower() in legal:
                continue
            entry = by_id.get(str(row.get("timbre") or ""))
            if entry is None or str(entry.gender) not in legal:
                return None          # cannot answer it -- let the model try
            # The voice answers the hedge; the NAME POOL then gets the final
            # word, so a resolved gender can never be incoherent with the name
            # the script already speaks aloud.
            resolved = _coherent_gender(row, str(entry.gender))
            if resolved != str(entry.gender):
                # The pool overruled the voice, so the voice must move too --
                # otherwise `_make_casting_validator` refuses the row for the
                # very mismatch this is fixing. Take an unused menu id of the
                # corrected gender; if there is none, let the model retry
                # rather than ship an incoherent pair.
                used = {str(r.get("timbre") or "") for r in rows
                        if isinstance(r, dict)}
                swap = next(
                    (e.menu_id for e in menu.entries
                     if str(e.gender) == resolved and e.menu_id not in used),
                    None,
                )
                if swap is None:
                    return None
                row["timbre"] = swap
            row["gender"] = resolved
            repaired += 1
        if not repaired:
            return None
        try:
            fixed = CastingVoices.model_validate(payload)
        except ValidationError:
            return None
        log.info(
            "[scifi_news_pro] casting gender resolved from the chosen voice "
            "on %d row(s) -- the model hedged, its timbre pick did not",
            repaired,
        )
        return fixed

    def _reconcile_voices(payload: dict) -> "bool | None":
        """A voice of the wrong gender is moved to an unused voice of the
        right one. Returns True if a row moved, False if nothing needed it,
        None if a row needs it and the stock of its gender is exhausted.

        THE DEFECT (4060 leg s03, 2026-10-16, gemma4-e2b writer). Both
        attempts cast the female "Ziyin" on m05, a male voice, and the
        validator's own message listed the four legal female ids. The typed
        retry repeated the same pick, the ladder exhausted, and a finished
        script died 64 s in, before any video. A voice/gender contradiction
        is a correctness defect with one checkable right answer, so Python
        answers it instead of asking again.

        THE GENDER STAYS, THE VOICE MOVES. The gender is the character (the
        script and description were written for it); the menu id is a pick
        from a list. `_coherent_gender` still gets its word first, so a name
        the pool CONFIDENTLY genders keeps the 10.08 law -- and when the pool
        sides with the voice, the gender is corrected and the voice kept.

        STABLE: the first unused id of that gender in menu order, so the same
        answer settles the same way every run. Never a shared larynx: if no id
        of that gender is free this declines and the failure stands.
        """
        rows = payload.get("cast")
        if not isinstance(rows, list) or not all(
                isinstance(r, dict) for r in rows):
            return None
        # ONLY THE ROWS THE VALIDATOR REFUSES ARE TOUCHED. A row whose voice
        # already matches its gender is left exactly as written (QA on
        # 9eebe29a: running the name pool over clean rows rewrote them, and
        # on a thin menu turned down a cast it could have fixed). A refused
        # row's old voice is not reserved -- it is leaving that row.
        def _mismatch(row: dict):
            entry = by_id.get(str(row.get("timbre") or ""))
            gender = str(row.get("gender") or "").strip().lower()
            if entry is None or gender not in legal:
                return None     # not this defect -- the validator decides
            return entry if str(entry.gender) != gender else None

        bad = [(row, _mismatch(row)) for row in rows]
        bad = [(row, entry) for row, entry in bad if entry is not None]
        bad_ids = {id(row) for row, _entry in bad}
        used = {str(r.get("timbre") or "") for r in rows
                if id(r) not in bad_ids}
        # The pool's word first: a row whose name it confidently genders as
        # its VOICE's gender keeps that voice, and holds it before any pick.
        pending = []
        for row, entry in bad:
            gender = _coherent_gender(
                row, str(row.get("gender")).strip().lower())
            if gender == str(entry.gender) and entry.menu_id not in used:
                row["gender"] = gender
                used.add(entry.menu_id)
            else:
                pending.append((row, entry, gender))
        moved = bool(bad)
        for row, entry, gender in pending:
            pick = next(
                (e.menu_id for e in menu.entries
                 if str(e.gender) == gender and e.menu_id not in used),
                None,
            )
            if pick is None:
                log.warning(
                    "[scifi_news_pro] casting voice repair: %r is %s on %s "
                    "(%s) and no %s voice is left unused -- declining",
                    row.get("name"), gender, entry.menu_id, entry.gender,
                    gender,
                )
                return None
            log.warning(
                "[scifi_news_pro] CASTING VOICE REPAIRED: %r is %s but the "
                "model gave %s, a %s voice; reassigned to %s (first unused %s "
                "voice) so the finished script ships",
                row.get("name"), gender, entry.menu_id, entry.gender, pick,
                gender,
            )
            used.add(pick)
            row["timbre"] = pick
            row["gender"] = gender
            moved = True
        return moved

    def _settle(failed_output: str) -> "CastingVoices | None":
        """Settle one of the model's own answers once its attempts are spent.

        Only the two deterministic defects are touched: an incomplete or
        substituted cast (`_complete_cast`) and a voice of the wrong gender
        (`_reconcile_voices`). Anything else -- a duplicate name, an unknown
        id, a schema failure -- is left as the model wrote it, so the caller's
        re-run of the real validator still refuses it.
        """
        try:
            payload = _otr_json.normalize_json_keys(json.loads(failed_output))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        _complete_cast(payload)
        if _reconcile_voices(payload) is None:
            return None
        try:
            return CastingVoices.model_validate(payload)
        except ValidationError:
            return None

    return _repair, _settle


def _shapes_for_speakers(treatment: Treatment, speakers: "list[str]",
                         final_draft: FinalDraft) -> "list[dict]":
    """Cast shapes keyed by the SPEAKER LABEL the model must return.

    THE DEFECT THIS AVOIDS (kibitz r1, Cursor and Fable independently).
    Dumping `treatment.cast_shapes` verbatim would carry the names the
    TREATMENT invented directly above an instruction to return one row per
    SCRIPT SPEAKER. On a salvaged episode those two name sets disagree,
    because the script writer mislabelled its own cast: the model would be
    handed `Dr. Michael Elowitz` in the shapes and `DR. MICHAEL ELOTWIZ` in
    the speaker list, sensibly answer with the treatment's people, and
    `_make_casting_validator` would refuse it for not matching the script,
    discarding a finished episode.

    The model is not being unreasonable; that prompt is self-contradicting.
    So the shapes are RE-KEYED onto the labels the script actually used, and
    a treatment character who never spoke is OMITTED rather than dangled in
    front of the model as a name it might return.

    THE SCRIPT'S LABELS WIN because the script is SEALED. Its speaker labels
    are already in `lines[].speaker`, already the ledger's identity for every
    downstream consumer, and renaming a character here would desync dialogue
    from cast. Matching runs through the parse's OWN resolver -- the same
    roster and alias rungs that produced the labels -- so this introduces no
    new matching policy and no fuzzy step.

    A speaker with NO matching shape is a salvage-adopted stranger. They are
    listed with empty descriptive fields rather than dropped: the model still
    has to cast them, and inventing a description for them here would put
    words in the treatment's mouth.
    """
    roster = build_speaker_roster(
        [shape.name for shape in treatment.cast_shapes],
        final_draft.alias_map(),
    )
    by_canonical = {shape.name: shape for shape in treatment.cast_shapes}
    out: "list[dict]" = []
    for label in speakers:
        canonical, _how = roster.resolve(label)
        shape = by_canonical.get(canonical) if canonical else None
        if shape is not None:
            row = shape.model_dump()
            # The label the SCRIPT used, which is what the validator compares
            # and what the ledger already carries.
            row["name"] = label
            out.append(row)
        else:
            out.append({
                "name": label, "role": "", "want": "", "pressure": "",
                "register": "",
            })
    return out


def _pass_casting(
    slot_fn,
    pack,
    final_draft: FinalDraft,
    treatment: Treatment,
    menu: VoiceMenu,
    speakers: "list[str] | None" = None,
) -> CastingVoices:
    """Assign one legal voice-stock entry to each finished-script speaker.

    ``speakers`` is the list this pass must cover. It is passed in rather than
    recomputed so that ONE list decides the prompt, the validator, the menu size
    and the row count. On a cameo episode the caller passes the speakers MINUS
    LEMMY, because his voice is pinned from the profile and was never on the
    menu -- asking the casting LLM to assign him one would either fail the
    validator or hand him a stranger's larynx.
    """
    _validate_selected_final_draft(final_draft, treatment=treatment)
    parsed = final_draft.parsed
    if speakers is None:
        speakers = _speakers_in_order(parsed)
    script_view = _script_view(parsed, treatment, include_news_read=False)
    shapes = json.dumps(
        _shapes_for_speakers(treatment, speakers, final_draft),
        ensure_ascii=False,
        indent=2,
    )
    user = (
        f"THE FINISHED SCRIPT:\n{script_view}\n\n"
        f"CAST SHAPES, KEYED BY THE SPEAKER LABEL YOU MUST RETURN:\n{shapes}\n\n"
        f"AVAILABLE VOICE STOCK (menu ids only):\n{menu.prompt_lines()}\n\n"
        f"Return exactly one entry per script speaker, using these EXACT "
        f"names and no others: {', '.join(speakers)}."
    )
    # Every answer the model gave, newest last, so the post-ladder settle
    # below works from the model's own words rather than a fresh guess.
    answers: "list[str]" = []

    def _record(_attempt: int, raw: str, _error) -> None:
        if raw:
            answers.append(raw)

    validator = _make_casting_validator(menu, speakers)
    try:
        # LLM slot: technical -- voice-stock assignment only.
        return structured_call(
            prompt=ProviderCapacityMessages([
                {
                    "role": "system",
                    "content": _seam(pack, "scifi_news_pro_casting_system"),
                },
                {"role": "user", "content": user},
            ]),
            schema=CastingVoices,
            slot_fn=slot_fn,
            base_temperature=_TEMP["casting_voices"],
            structural_retry_temperature=_TEMP["casting_voices"] / 2.0,
            # The deterministic rung runs FIRST and can settle a hedged gender
            # with no model call at all; anything it declines still gets the
            # typed prompt, and whatever it returns is re-validated.
            repair_prompt_factory=make_dispatching_repair_factory(
                deterministic_repair=_make_casting_repair(menu, speakers),
            ),
            post_validator=validator,
            max_new_tokens=None,
            helper_name="scifi_news_pro_casting_voices",
            on_attempt_complete=_record,
        )
    except StructuredCallFailedError as exc:
        # THE MODEL HAS HAD ITS ATTEMPTS (PBUG-20261017-02,
        # `_reconcile_voices`). A cast whose only defect is deterministic -- a
        # voice of the wrong gender, an uncast speaker -- is settled from the
        # newest answer that settles, and the REAL validator judges the
        # result. Nothing else is forgiven: an answer the settle cannot make
        # valid falls through to the same NewsProCastError as before.
        settle = _make_casting_settle(menu, speakers)
        for raw in reversed(answers):
            settled = settle(raw)
            if settled is not None and validator(settled) is None:
                log.warning(
                    "[scifi_news_pro] casting_voices settled deterministically "
                    "after %d model attempt(s) (last error: %s)",
                    exc.attempts, exc.last_error,
                )
                return settled
        raise NewsProCastError(
            "casting_voices", str(exc.last_error), exc.attempts
        ) from exc


def _assign_voices(casting: CastingVoices, menu: VoiceMenu,
                   rng: random.Random,
                   speaker_order: "list[str]",
                   decision=None) -> "list[dict]":
    """r3/M8: returns COMPLETE ledger cast rows (set_cast contract):
    python-prebaked ANNOUNCER c01 (kokoro) + characters c02.. in
    first-appearance order. House-character larynx identity stays empty
    until CastLock owns it -- a kokoro graph must not credit Bark from a
    pending writer ledger. The menu still unique-checks timbre picks; those
    ids are not written as v2/* presets. LEMMY keeps his writer-stage Bark
    identity; CastLock clears it when the character engine is not Bark.

    On a cameo episode LEMMY is SYNTHESIZED here rather than looked up: the
    casting artifact never covered him, because the menu he would have been cast
    from never offered his voice. He still occupies his real position in
    ``speaker_order``, so the assembly gate (speaker set == cast rows) holds by
    construction -- he is in the script AND in the cast, and absent only from
    the casting LLM's answer.
    """
    by_id = menu.by_id()
    by_name = {c.name: c for c in casting.cast}
    announcer = dict(_POOLS.pick_announcer(rng))
    announcer["char_id"] = "c01"
    rows: "list[dict]" = [announcer]
    taken: set[str] = set()
    cameo_in_play = bool(decision is not None and decision.lemmy_hit)
    for i, name in enumerate(speaker_order):
        if cameo_in_play and _is_lemmy(name):
            # Identity from the profile, never from the model or the menu.
            rows.append({
                "char_id": f"c{i + 2:02d}",
                "name": LEMMY_NAME,
                "appearance": _POOLS.LEMMY_PROFILE["appearance"],
                "presence": _POOLS.LEMMY_PROFILE["presence"],
                "voice_cue": _POOLS.LEMMY_PROFILE["voice_cue"],
                "gender": _POOLS.LEMMY_PROFILE["gender"],
                "tts_model": "bark",
                "voice_preset": _POOLS.LEMMY_PROFILE["voice_preset"],
                "voice_params": None,
            })
            continue
        cv = by_name.get(name)
        if cv is None:
            raise NewsProCastError(
                "casting_voices",
                f"speaker {name!r} missing from validated casting -- "
                f"speaker-set equality gate should have caught this")
        entry = by_id.get(cv.timbre)
        if entry is None or cv.timbre in taken:
            raise NewsProCastError(
                "casting_voices",
                f"{name}: timbre {cv.timbre!r} unknown or already taken "
                f"post-validation -- validator drift")
        taken.add(cv.timbre)
        rows.append({
            "char_id": f"c{i + 2:02d}",
            "name": cv.name,
            "appearance": cv.appearance,
            "presence": cv.presence,
            "voice_cue": cv.register,
            "gender": cv.gender,
            "tts_model": "",
            "voice_preset": "",
            "voice_params": None,
        })
    return rows


# ---------------------------------------------------------------------------
# P7 -- pure-python assembly (doc s7)
# ---------------------------------------------------------------------------

def _scene_character_word_counts(parsed: ParsedScript) -> "tuple[int, ...]":
    return tuple(
        sum(canonical_word_count(line.text) for line in scene.lines)
        for scene in parsed.scenes
    )


def _parsed_payload(parsed: ParsedScript, *, normalizations: bool = True) -> dict:
    payload = {
        "title": parsed.title,
        "music_open": parsed.music_open,
        "music_inter": [list(row) for row in parsed.music_inter],
        "music_close": parsed.music_close,
        "announcer_intro": list(parsed.announcer_intro),
        "scenes": [
            {
                "n": scene.n,
                "setting": scene.setting,
                "lines": [
                    {"speaker": line.speaker, "text": line.text}
                    for line in scene.lines
                ],
            }
            for scene in parsed.scenes
        ],
        "announcer_outro": list(parsed.announcer_outro),
        "coda": parsed.coda,
        "character_word_count": parsed.character_word_count,
        "announcer_word_count": parsed.announcer_word_count,
    }
    if normalizations:
        payload["normalizations"] = list(parsed.normalizations)
    return payload


def _canonical_sha256(value: Any) -> str:
    return _sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _proof_entry_payload(entry: ProofMapEntry) -> dict:
    return {
        "line_id": entry.line_id,
        "constituents": [
            {
                "text": proof.text,
                "artifact": proof.artifact,
                "span": list(proof.span),
            }
            for proof in entry.constituents
        ],
    }

def _prove_constituents(constituents, artifact_name: str, artifact_norm: str,
                        merged_text: str, line_id: str) -> "list[dict]":
    """Gate (a), per CONSTITUENT (r2/M4): every constituent line text
    (whitespace-normalized) must be a substring of its NAMED LLM
    artifact, and the merged row text must equal the space-join of its
    proven constituents."""
    proofs: "list[dict]" = []
    for text in constituents:
        norm = _norm_ws(text)
        idx = artifact_norm.find(norm)
        if idx < 0:
            raise NewsProAssembleError(
                "assemble",
                f"verbatim proof FAILED for line {line_id}: constituent "
                f"{norm[:80]!r} is not a substring of artifact "
                f"{artifact_name!r} -- python never writes dialogue")
        proofs.append({
            "text": norm,
            "artifact": artifact_name,
            "span": [idx, idx + len(norm)],
        })
    joined = " ".join(_norm_ws(t) for t in constituents)
    if _norm_ws(merged_text) != joined:
        raise NewsProAssembleError(
            "assemble",
            f"merged row {line_id} text != space-join of its proven "
            f"constituents")
    return proofs


def _build_proof_map(parsed: ParsedScript, treatment: Treatment,
                     normalized_source: str) -> "tuple[ProofMapEntry, ...]":
    """Build every spoken-row proof without touching a ledger or meta."""
    artifact_norm = _norm_ws(normalized_source)
    if not artifact_norm:
        raise NewsProAssembleError(
            "assemble", "winning draft artifact is empty")
    news_norm = _norm_ws(treatment.news_close_read)
    entries: "list[ProofMapEntry]" = []

    def _append(line_id: str, constituents, merged_text: str,
                artifact_name: str, source_norm: str) -> None:
        rows = _prove_constituents(
            constituents, artifact_name, source_norm, merged_text, line_id)
        entries.append(ProofMapEntry(
            line_id=line_id,
            constituents=tuple(
                ConstituentProof(
                    text=row["text"], artifact=row["artifact"],
                    span=(int(row["span"][0]), int(row["span"][1])),
                )
                for row in rows
            ),
        ))

    for index, text in enumerate(parsed.announcer_intro, start=1):
        _append(
            f"shot_000_b{index}", [text], text,
            "winning_draft", artifact_norm,
        )

    for scene in parsed.scenes:
        runs: "list[tuple[str, list[str]]]" = []
        for line in scene.lines:
            if runs and runs[-1][0] == line.speaker:
                runs[-1][1].append(line.text)
            else:
                runs.append((line.speaker, [line.text]))
        shot_id = f"shot_{scene.n:03d}"
        for index, (_speaker, texts) in enumerate(runs, start=1):
            merged = " ".join(_norm_ws(text) for text in texts)
            _append(
                f"{shot_id}_b{index}", texts, merged,
                "winning_draft", artifact_norm,
            )

    if not parsed.scenes:
        raise NewsProAssembleError("assemble", "script has no scenes")
    post_shot = f"shot_{parsed.scenes[-1].n + 1:03d}"
    post_index = 0
    for text in parsed.announcer_outro:
        post_index += 1
        _append(
            f"{post_shot}_b{post_index}", [text], text,
            "winning_draft", artifact_norm,
        )
    post_index += 1
    _append(
        f"{post_shot}_b{post_index}", [parsed.coda], parsed.coda,
        "winning_draft", artifact_norm,
    )
    post_index += 1
    _append(
        f"{post_shot}_b{post_index}", [treatment.news_close_read],
        treatment.news_close_read, "treatment.news_close_read", news_norm,
    )
    ids = [entry.line_id for entry in entries]
    if len(ids) != len(set(ids)):
        raise NewsProAssembleError(
            "assemble", f"proof map contains duplicate line ids: {ids}")
    return tuple(entries)


def _attempt_payload(trace: PassAttemptTrace) -> dict:
    return {
        "attempt": trace.attempt,
        "temperature": trace.temperature,
        "output_budget_mode": trace.output_budget_mode,
        "requested_max_new_tokens": None,
        "outcome": trace.outcome,
        "selected": trace.selected,
        "parse_defects": list(trace.parse_defects),
        "character_words": trace.character_words,
        "scene_character_words": list(trace.scene_character_words),
    }


def _final_draft_seal_payload(
    *,
    raw_sha256: str,
    normalized_sha256: str,
    parsed_sha256: str,
    proof_map_sha256: str,
    p3_attempts: "tuple[PassAttemptTrace, ...]",
    cast_roster: "tuple[str, ...]",
) -> dict:
    return {
        "raw_sha256": raw_sha256,
        "normalized_sha256": normalized_sha256,
        "parsed_sha256": parsed_sha256,
        "proof_map_sha256": proof_map_sha256,
        "p3_attempts": [_attempt_payload(row) for row in p3_attempts],
        "cast_roster": list(cast_roster),
    }


def _validate_attempt_sequence(
    label: str,
    rows: "tuple[PassAttemptTrace, ...]",
) -> None:
    if not rows:
        return
    if any(type(row) is not PassAttemptTrace for row in rows):
        raise NewsProScriptError(
            "final_draft",
            f"{label} attempts must contain exact PassAttemptTrace artifacts",
        )
    if tuple(row.attempt for row in rows) != tuple(range(1, len(rows) + 1)):
        raise NewsProScriptError(
            "final_draft", f"{label} attempts must be contiguous from 1"
        )
    # Usually the last: an accepted attempt ends the ladder. The salvage may go
    # back to an earlier one.
    if sum(row.selected for row in rows) != 1:
        raise NewsProScriptError(
            "final_draft",
            f"{label} must have exactly one selected attempt",
        )


def build_final_draft(
    raw_source: str,
    parsed: ParsedScript,
    treatment: Treatment,
    *,
    p3_attempts: "tuple[PassAttemptTrace, ...]" = (),
    salvaged: bool = False,
    speaker_aliases: "dict[str, list[str]] | None" = None,
) -> FinalDraft:
    """Build proof and hash seals for the sole accepted P3 artifact."""
    p3_attempts = tuple(p3_attempts)
    _validate_attempt_sequence("P3", p3_attempts)
    normalized = normalize_scifi_news_pro_markup_text(raw_source)
    cast_names = [shape.name for shape in treatment.cast_shapes]
    # RE-PARSE THE WAY IT WAS FIRST PARSED. Same roster, same aliases, same
    # salvage setting -- otherwise this is not re-verifying the artifact, it
    # is parsing a different document and calling the difference a defect.
    aliases = dict(speaker_aliases or {})
    authoritative, defects = parse_scifi_news_pro_markup(
        raw_source, cast_names, aliases, salvage=salvaged)
    if authoritative is None:
        raise NewsProParseError(
            "final_draft",
            "raw source does not parse: " + render_defects(defects),
        )
    if _parsed_payload(authoritative) != _parsed_payload(parsed):
        raise NewsProParseError(
            "final_draft",
            "provided ParsedScript does not match the authoritative raw parse",
        )
    proof_map = _build_proof_map(authoritative, treatment, normalized)
    raw_hash = _sha256(raw_source)
    normalized_hash = _sha256(normalized)
    parsed_hash = _canonical_sha256(_parsed_payload(authoritative))
    proof_hash = _canonical_sha256([
        _proof_entry_payload(entry) for entry in proof_map
    ])
    artifact_hash = _canonical_sha256(_final_draft_seal_payload(
        raw_sha256=raw_hash,
        normalized_sha256=normalized_hash,
        parsed_sha256=parsed_hash,
        proof_map_sha256=proof_hash,
        p3_attempts=p3_attempts,
        cast_roster=tuple(cast_names),
    ))
    return FinalDraft(
        raw_source=raw_source,
        normalized_source=normalized,
        parsed=authoritative,
        proof_map=proof_map,
        p3_attempts=p3_attempts,
        # THE PARSE CONDITIONS MUST TRAVEL WITH THE DRAFT, and forgetting them
        # here cost a live leg on 2026-08-24. The field and the accessor were
        # added and `build_final_draft` was taught to USE them -- but the
        # constructor was never given them, so every draft carried
        # `salvaged=False` and an EMPTY alias map. `_validate_final_draft_integrity`
        # then re-parsed the same raw source under DIFFERENT rules than the
        # ones that produced it, got a different artifact, and reported
        # "parsed artifact seal is stale" for a draft nothing had touched.
        #
        # WORSE THAN A PLAIN OMISSION: it fired ONLY when a speaker actually
        # resolved through an alias -- i.e. exactly the episodes the alias work
        # exists to save -- so the fix broke the case it was written for while
        # leaving every already-passing episode green.
        salvaged=bool(salvaged),
        speaker_aliases=tuple(
            (name, tuple(values)) for name, values in sorted(aliases.items())),
        cast_roster=tuple(cast_names),
        hashes=FinalDraftHashes(
            raw_sha256=raw_hash,
            normalized_sha256=normalized_hash,
            parsed_sha256=parsed_hash,
            proof_map_sha256=proof_hash,
            artifact_sha256=artifact_hash,
        ),
    )


def _validate_final_draft_integrity(label: str, draft: Any) -> None:
    """Recompute every structural/proof seal on the accepted artifact."""
    if type(draft) is not FinalDraft:
        raise NewsProScriptError(
            "final_draft", f"{label} must be an exact FinalDraft artifact"
        )
    if type(draft.hashes) is not FinalDraftHashes:
        raise NewsProScriptError(
            "final_draft", f"{label}.hashes must be FinalDraftHashes"
        )
    if type(draft.parsed) is not ParsedScript:
        raise NewsProScriptError(
            "final_draft", f"{label}.parsed must be ParsedScript"
        )
    if not isinstance(draft.raw_source, str) or not isinstance(
        draft.normalized_source, str
    ):
        raise NewsProScriptError(
            "final_draft", f"{label} source fields must be strings"
        )
    if type(draft.p3_attempts) is not tuple:
        raise NewsProScriptError(
            "final_draft", f"{label} attempt receipts must be a tuple"
        )
    _validate_attempt_sequence(f"{label} P3", draft.p3_attempts)

    roster = draft.cast_roster
    if (type(roster) is not tuple or not roster
            or any(not isinstance(name, str) or not name.strip()
                   for name in roster)):
        raise NewsProScriptError(
            "final_draft", f"{label} carries no locked cast roster"
        )

    normalized = normalize_scifi_news_pro_markup_text(draft.raw_source)
    if normalized != draft.normalized_source:
        raise NewsProScriptError(
            "final_draft", f"{label} normalized source seal is stale"
        )
    # The SAME roster the build parsed against -- never one rebuilt from the
    # output's speakers (see FinalDraft.cast_roster).
    authoritative, defects = parse_scifi_news_pro_markup(
        draft.raw_source, list(roster),
        draft.alias_map(), salvage=draft.salvaged,
    )
    if authoritative is None:
        raise NewsProScriptError(
            "final_draft",
            f"{label} raw source no longer parses: {render_defects(defects)}",
        )
    if _parsed_payload(authoritative) != _parsed_payload(draft.parsed):
        raise NewsProScriptError(
            "final_draft", f"{label} parsed artifact seal is stale"
        )

    if type(draft.proof_map) is not tuple:
        raise NewsProScriptError(
            "final_draft", f"{label}.proof_map must be an immutable tuple"
        )
    line_ids: list[str] = []
    source_norm = _norm_ws(draft.normalized_source)
    for entry in draft.proof_map:
        if type(entry) is not ProofMapEntry or type(
            entry.constituents
        ) is not tuple:
            raise NewsProScriptError(
                "final_draft", f"{label} proof map contains a forged row"
            )
        if not isinstance(entry.line_id, str) or not entry.line_id:
            raise NewsProScriptError(
                "final_draft", f"{label} proof line id is invalid"
            )
        line_ids.append(entry.line_id)
        for proof in entry.constituents:
            if (
                type(proof) is not ConstituentProof
                or type(proof.span) is not tuple
                or len(proof.span) != 2
                or any(type(value) is not int for value in proof.span)
                or proof.span[0] < 0
                or proof.span[1] < proof.span[0]
                or not isinstance(proof.text, str)
                or not isinstance(proof.artifact, str)
            ):
                raise NewsProScriptError(
                    "final_draft", f"{label} contains a forged proof"
                )
            if proof.artifact == "winning_draft" and (
                proof.span[1] > len(source_norm)
                or source_norm[proof.span[0]:proof.span[1]] != proof.text
            ):
                raise NewsProScriptError(
                    "final_draft", f"{label} proof span no longer resolves"
                )
    if len(line_ids) != len(set(line_ids)):
        raise NewsProScriptError(
            "final_draft", f"{label} proof line ids are not unique"
        )

    raw_hash = _sha256(draft.raw_source)
    normalized_hash = _sha256(draft.normalized_source)
    parsed_hash = _canonical_sha256(_parsed_payload(draft.parsed))
    proof_hash = _canonical_sha256([
        _proof_entry_payload(entry) for entry in draft.proof_map
    ])
    artifact_hash = _canonical_sha256(_final_draft_seal_payload(
        raw_sha256=raw_hash,
        normalized_sha256=normalized_hash,
        parsed_sha256=parsed_hash,
        proof_map_sha256=proof_hash,
        p3_attempts=draft.p3_attempts,
        cast_roster=roster,
    ))
    expected = FinalDraftHashes(
        raw_sha256=raw_hash,
        normalized_sha256=normalized_hash,
        parsed_sha256=parsed_hash,
        proof_map_sha256=proof_hash,
        artifact_sha256=artifact_hash,
    )
    if draft.hashes != expected:
        raise NewsProScriptError(
            "final_draft", f"{label} hash seal does not match its content"
        )


def _validate_selected_final_draft(
    draft: FinalDraft,
    *,
    treatment: "Treatment | None" = None,
) -> None:
    _validate_final_draft_integrity("selected final draft", draft)
    if not draft.p3_attempts:
        raise NewsProScriptError(
            "final_draft", "selected draft has no observed P3 attempts"
        )
    if treatment is not None:
        if list(draft.cast_roster) != [s.name for s in treatment.cast_shapes]:
            raise NewsProScriptError(
                "final_draft",
                "selected draft roster does not match its treatment cast",
            )
        expected_proof = _build_proof_map(
            draft.parsed, treatment, draft.normalized_source
        )
        if draft.proof_map != expected_proof:
            raise NewsProScriptError(
                "final_draft",
                "selected draft proof map does not match treatment/source",
            )


def _final_draft_ledger_payload(draft: FinalDraft) -> dict:
    _validate_final_draft_integrity("ledger final draft", draft)
    return {
        "raw_sha256": draft.hashes.raw_sha256,
        "normalized_sha256": draft.hashes.normalized_sha256,
        "parsed_sha256": draft.hashes.parsed_sha256,
        "proof_map_sha256": draft.hashes.proof_map_sha256,
        "artifact_sha256": draft.hashes.artifact_sha256,
        "p3_attempts": [
            _attempt_payload(row) for row in draft.p3_attempts
        ],
    }


def _assemble(
    led: Any,
    final_draft: FinalDraft,
    treatment: Treatment,
    cast_rows: "list[dict]",
    payload: "dict[str, Any]",
    *,
    owner_bank: str,
) -> None:
    """Emit ALL FIVE ledger hierarchies (r1/S2) with the proof gates.
    Incremental led.save() after the preamble and after each scene.
    Ambiguity is a structural upstream failure, never a silent fix; timing stays unset
    (SceneSequencer owns it downstream)."""
    _validate_selected_final_draft(final_draft, treatment=treatment)
    parsed = final_draft.parsed
    winning_draft_text = final_draft.normalized_source
    draft_norm = _norm_ws(winning_draft_text)
    if not draft_norm:
        raise NewsProAssembleError(
            "assemble", "selected FinalDraft normalized source is empty")
    news_read_norm = _norm_ws(treatment.news_close_read)
    proof_by_id = {
        entry.line_id: entry for entry in final_draft.proof_map
    }
    consumed_proof_ids: "set[str]" = set()
    meta = _ledger_meta(led)

    # Gate (b): parsed speaker set == cast row names (minus ANNOUNCER).
    spoken = set(_speakers_in_order(parsed))
    cast_names = {r["name"] for r in cast_rows} - {ANNOUNCER_NAME}
    if spoken != cast_names:
        raise NewsProAssembleError(
            "assemble",
            f"speaker set {sorted(spoken)} != cast rows {sorted(cast_names)}")
    # Gate (c): skeleton complete (the parser guarantees this on a
    # defect-free parse; re-assert cheaply).
    if not (parsed.music_open and parsed.music_close and parsed.coda
            and parsed.announcer_intro and parsed.announcer_outro
            and parsed.scenes):
        raise NewsProAssembleError("assemble", "skeleton incomplete")
    # Gate (e): every cast member speaks (parser CAST_MEMBER_SILENT
    # guarantees; equality in gate (b) re-covers it).

    char_id_by_name = {
        r["name"]: r["char_id"] for r in cast_rows
        if r["name"] != ANNOUNCER_NAME
    }

    led.set_cast(cast_rows)
    meta["cast_status"] = "locked"

    scene_rows: "list[dict]" = []
    shot_rows: "list[dict]" = []
    beat_rows: "list[dict]" = []
    line_rows: "list[dict]" = []
    music_rows: "list[dict]" = []
    proof_map: "list[dict]" = []

    def _music_sentinel(shot_id: str, role: str, seq: int = 0) -> dict:
        # Exact sentinel row shape (r2/M5 + r3/M1): text "", char_id ==
        # speaker_role == the role string, NO line-level cue_id (music[]
        # is the cue authority). `seq` disambiguates MULTIPLE inter cues
        # after one scene (kibitz r2 M4); the first keeps the stable id.
        lid = f"{shot_id}_music" if seq == 0 else f"{shot_id}_music_{seq + 1}"
        return {
            "line_id": lid, "beat_id": lid, "shot_id": shot_id,
            "char_id": role, "speaker_role": role, "boundary": None,
            "text": "",
        }

    def _spoken_row(line_id: str, shot_id: str, char_id: str, role: str,
                    text: str, boundary: "str | None",
                    constituents, artifact_name: str,
                    artifact_norm: str, *, speaker: str) -> dict:
        del artifact_norm  # pure proof construction already consumed it
        entry = proof_by_id.get(line_id)
        if entry is None or line_id in consumed_proof_ids:
            raise NewsProAssembleError(
                "assemble",
                f"spoken row {line_id} has no unique prebuilt proof entry",
            )
        expected = tuple(_norm_ws(value) for value in constituents)
        actual = tuple(proof.text for proof in entry.constituents)
        if expected != actual:
            raise NewsProAssembleError(
                "assemble",
                f"spoken row {line_id} constituents disagree with its "
                "prebuilt proof entry",
            )
        if any(proof.artifact != artifact_name
               for proof in entry.constituents):
            raise NewsProAssembleError(
                "assemble",
                f"spoken row {line_id} proof artifact drifted from "
                f"{artifact_name!r}",
            )
        if _norm_ws(text) != " ".join(expected):
            raise NewsProAssembleError(
                "assemble",
                f"spoken row {line_id} text differs from proven constituents",
            )
        consumed_proof_ids.add(line_id)
        proof_map.append(_proof_entry_payload(entry))
        return {
            "line_id": line_id, "beat_id": line_id, "shot_id": shot_id,
            # PBUG-20260814-01: the spoken row names its own speaker. The
            # beat below reads it back off this row rather than being
            # handed it a second time, so the two can never disagree.
            "speaker": speaker,
            "char_id": char_id, "speaker_role": role, "boundary": boundary,
            "text": _norm_ws(text),
        }

    def _beat(line_row: dict, scene_id: "str | None") -> None:
        beat_rows.append({
            "beat_id": line_row["beat_id"], "shot_id": line_row["shot_id"],
            "scene_id": scene_id, "speaker": line_row["speaker"],
            "char_id": line_row["char_id"],
            "line_ids": [line_row["line_id"]],
        })

    # --- preamble: shot_000 (fixture-truth intro char_id "announcer") ---
    shot_rows.append({
        "shot_id": "shot_000", "scene_id": None, "description": "preamble",
    })
    opening_sentinel = _music_sentinel("shot_000", "music_open")
    line_rows.append(opening_sentinel)
    music_rows.append({
        "cue_id": "opening",
        "description": parsed.music_open,
        "generation_prompt": parsed.music_open,
        "placement": "opening",
        "anchor_line_id": opening_sentinel["line_id"],
    })
    for k, text in enumerate(parsed.announcer_intro):
        row = _spoken_row(
            f"shot_000_b{k + 1}", "shot_000", "announcer", "announcer",
            text, "shot_start" if k == 0 else "beat_start",
            [text], "winning_draft", draft_norm, speaker=ANNOUNCER_NAME)
        line_rows.append(row)
        _beat(row, None)
    led.set_lines(line_rows)
    led.save()

    # --- scenes -------------------------------------------------------
    # kibitz r2 M4 (2026-07-10): a dict keyed on the scene silently
    # dropped every inter cue after the first; keep them ALL, in order.
    inter_by_scene: "dict[int, list[str]]" = {}
    for n, cue in parsed.music_inter:
        inter_by_scene.setdefault(n, []).append(cue)
    inter_seq = 0
    for scene in parsed.scenes:
        scene_id = f"s{scene.n:02d}"
        shot_id = f"shot_{scene.n:03d}"
        scene_rows.append({
            "scene_id": scene_id, "description": scene.setting,
        })
        shot_rows.append({
            "shot_id": shot_id, "scene_id": scene_id,
            "description": scene.setting,
        })
        # Merge consecutive same-speaker constituent runs (r2/M4).
        runs: "list[tuple[str, list[str]]]" = []
        for ln in scene.lines:
            if runs and runs[-1][0] == ln.speaker:
                runs[-1][1].append(ln.text)
            else:
                runs.append((ln.speaker, [ln.text]))
        for k, (speaker, texts) in enumerate(runs):
            merged = " ".join(_norm_ws(t) for t in texts)
            row = _spoken_row(
                f"{shot_id}_b{k + 1}", shot_id, char_id_by_name[speaker],
                "character", merged,
                "shot_start" if k == 0 else "beat_start",
                texts, "winning_draft", draft_norm, speaker=speaker)
            line_rows.append(row)
            _beat(row, scene_id)
        for k, cue in enumerate(inter_by_scene.get(scene.n, [])):
            inter_seq += 1
            inter_sentinel = _music_sentinel(
                shot_id, "music_inter", k,
            )
            line_rows.append(inter_sentinel)
            music_rows.append({
                "cue_id": f"inter_{inter_seq:02d}",
                "description": cue,
                "generation_prompt": cue,
                "placement": "interstitial",
                "anchor_line_id": inter_sentinel["line_id"],
            })
        led.set_lines(line_rows)
        led.save()

    # --- postamble: final shot. ALL scifi_news_pro announcer rows carry the
    # SENTINEL char_id "announcer" (22nd live smoke 2026-07-10: a
    # cast-keyed downstream mutator in the freeze cascade flipped a c01
    # postamble row to character+skip with no breadcrumb -> Phase 10
    # critical gap. The sentinel id is exempt from every cast-keyed
    # code path by design; the announcer TTS bus keys on speaker_role.
    # The legacy fixture's c01 postamble was a legacy-lane quirk scifi_news_pro
    # does not copy.) --------------------------------------------------
    post_shot = f"shot_{parsed.scenes[-1].n + 1:03d}"
    shot_rows.append({
        "shot_id": post_shot, "scene_id": None, "description": "postamble",
    })
    k = 0
    for text in parsed.announcer_outro:
        k += 1
        row = _spoken_row(
            f"{post_shot}_b{k}", post_shot, "announcer", "announcer", text,
            "shot_start" if k == 1 else "beat_start",
            [text], "winning_draft", draft_norm, speaker=ANNOUNCER_NAME)
        line_rows.append(row)
        _beat(row, None)
    # CODA bridge row (announcer-spoken pivot, from the draft).
    k += 1
    row = _spoken_row(
        f"{post_shot}_b{k}", post_shot, "announcer", "announcer",
        parsed.coda, "beat_start", [parsed.coda], "winning_draft",
        draft_norm, speaker=ANNOUNCER_NAME)
    line_rows.append(row)
    _beat(row, None)
    # News-read row: LLM-authored (treatment.news_close_read),
    # python-APPENDED (r1/C1). The legacy coda append lives in legacy
    # composition (writer I.5), which this lane never runs -- no double
    # append by construction (doc s14 item 7).
    k += 1
    row = _spoken_row(
        f"{post_shot}_b{k}", post_shot, "announcer", "announcer",
        treatment.news_close_read, "beat_start",
        [treatment.news_close_read], "treatment.news_close_read",
        news_read_norm, speaker=ANNOUNCER_NAME)
    line_rows.append(row)
    _beat(row, None)
    closing_sentinel = _music_sentinel(post_shot, "music_close")
    line_rows.append(closing_sentinel)
    music_rows.append({
        "cue_id": "closing",
        "description": parsed.music_close,
        "generation_prompt": parsed.music_close,
        "placement": "closing",
        "anchor_line_id": closing_sentinel["line_id"],
    })

    led.set_scenes(scene_rows)
    led.set_shots(shot_rows)
    led.set_beats(beat_rows)
    led.set_lines(line_rows)
    led.set_music(music_rows)

    missing_proofs = sorted(set(proof_by_id) - consumed_proof_ids)
    if missing_proofs:
        raise NewsProAssembleError(
            "assemble",
            f"prebuilt proof entries were not consumed: {missing_proofs}",
        )

    _news_pro_meta(led)["proof_map"] = proof_map

    from ._otr_content_authorship import stamp_receipt
    meta = _ledger_meta(led)
    # B1 (bake-off): provenance is the SELECTED lane id (scifi_scifi_news_pro_v2/v3),
    # never the base -- the writer already stamped meta.source_bank to it, so
    # this setdefault is a no-op on the live path and keeps the direct-call
    # tests self-consistent.
    meta.setdefault("source_bank", owner_bank)
    # EVERY CAST MEMBER GETS A VOICE, and the operator's ruling (2026-08-02)
    # names two exits: write the lines, or remove the character. This lane
    # takes the second (operator, 2026-09-13: "delete the member."), because
    # the gate inside stamp_receipt would otherwise refuse and kill the
    # episode (PBUG-20260913-02). This is the last point before the receipt's
    # proofs are minted, any line is voiced, or a portrait or credit exists;
    # the voice ASSIGNMENT already sitting on the cast row leaves with the
    # row, and the draft proof entries the removed lines consumed leave the
    # proof map with them.
    from ._otr_cast_voice_coverage import remove_silent_cast_members
    removal = remove_silent_cast_members(led.data, owner_bank=owner_bank)
    if removal["removed"]:
        log.warning(
            "[scifi_news_pro] cast coverage: removed %s -- no sayable line "
            "(operator ruling 2026-08-02: write the lines or remove the "
            "character); %d line(s), %d beat(s), %d shot(s) went with them; "
            "cast %d -> %d",
            ", ".join("%s (%s)" % (m.get("name") or "?", m.get("char_id") or "?")
                      for m in removal["removed"]),
            len(removal["line_ids"]), len(removal["beat_ids"]),
            len(removal["shot_ids"]), removal["cast_before"], removal["cast_after"])
    stamp_receipt(
        led.data, owner_bank=owner_bank,
        accepted_artifacts={
            "winning_script": winning_draft_text,
            "final_treatment": (
                treatment.model_dump(mode="json")
                if hasattr(treatment, "model_dump") else treatment.__dict__
            ),
        },
    )

    # Content-owned Phase 7 (720-bakeoff C2 / S2 P1.3): stamp the TTS
    # DELIVERY text (Dr. -> Doctor, digits -> words) onto a separate
    # text_for_tts field WITHOUT touching the sealed canonical text /
    # counts / proof map. This restores the pronunciation the P0 fold
    # switched off (the freeze cascade skips legacy Phase 7 under
    # content_owned_readonly) and is what the voice node speaks via the
    # delivery resolver. Stamped BEFORE save so the C1 durable-identity
    # merge carries it forward across the downstream cast-lock re-saves
    # (canonical text is asserted unchanged for this lane, so the stamp
    # is retained; a changed line would invalidate it -> resolver fails
    # loud rather than speaking stale delivery text).
    from ._otr_readiness import stamp_text_for_tts_delivery
    stamp_text_for_tts_delivery(led)

    # REQUIRED: the TTS delivery stamp is what the voice nodes read.
    require_ledger_save(led, "the TTS delivery-text stamp")


# ---------------------------------------------------------------------------
# P8 -- ledger audit (audit-only through S3; r2/M6+CUT1)
# ---------------------------------------------------------------------------

def _script_view(parsed: ParsedScript, treatment: Treatment,
                 *, include_news_read: bool = True) -> str:
    """Human-shaped assembled view for P6/P8 prompts (python-rendered
    from the parsed artifacts; no ledger dependency -- pure module)."""
    lines = [
        f"TITLE: {parsed.title}",
        f"MUSIC: {parsed.music_open}",
    ]
    for t in parsed.announcer_intro:
        lines.append(f"{ANNOUNCER_NAME}: {t}")
    inter_by_scene: "dict[int, list[str]]" = {}
    for scene_after, cue in parsed.music_inter:
        inter_by_scene.setdefault(scene_after, []).append(cue)
    for scene in parsed.scenes:
        lines.append(f"SCENE {scene.n}: {scene.setting}")
        for ln in scene.lines:
            lines.append(f"{ln.speaker}: {ln.text}")
        for cue in inter_by_scene.get(scene.n, []):
            lines.append(f"MUSIC: {cue}")
    for t in parsed.announcer_outro:
        lines.append(f"{ANNOUNCER_NAME}: {t}")
    lines.append(f"CODA: {parsed.coda}")
    if include_news_read:
        lines.append(f"{ANNOUNCER_NAME} (closing news read): "
                     f"{treatment.news_close_read}")
    lines.extend([f"MUSIC: {parsed.music_close}", "END."])
    return "\n".join(lines)


def _apply_fable_safety_cleanup(
    raw_source: str,
    parsed: ParsedScript,
    treatment: Treatment,
    *,
    technical_fn,
) -> "tuple[str, ParsedScript, Treatment, dict[str, Any]]":
    """Return the script unchanged; there is no content cleanup.

    No content guardrails on generated episodes (operator directive
    2026-08-05). The script is returned exactly as written, and the receipt
    below keeps its established shape so the caller's ledger field never
    loses a value.
    """
    del technical_fn  # unused: this function makes no model call
    return raw_source, parsed, treatment, {
        "status": "retired_no_content_policy",
        "hits": [],
        "patch_count": 0,
    }


# ---------------------------------------------------------------------------
# Tail handoff (r4/M3: plain, runner-local; the WRITER builds
# WriterTailContext from these parts -- acyclic import graph)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NewsProOutlineView:
    """The tail's outline duck-type: .premise + .title (+ .setting for
    forensics). scifi_news_pro: premise = the treatment's dramatic-question line,
    title = the treatment title."""

    premise: str
    title: str
    setting: str = ""


@dataclass
class NewsProTailParts:
    outline_view: NewsProOutlineView
    canon: Any
    final_title_override: str
    run_story_spine: bool = False   # the P4/P5/P8 loop is this lane's spine
    refine_active: bool = False     # refine loop unsupported S1-S3
    scifi_news_pro_meta: "dict | None" = None


_TIME_OF_DAY_WORDS = (
    ("midnight", "night"), ("night", "night"), ("dawn", "dawn"),
    ("sunrise", "dawn"), ("morning", "morning"), ("noon", "midday"),
    ("midday", "midday"), ("afternoon", "afternoon"), ("dusk", "dusk"),
    ("sunset", "dusk"), ("evening", "evening"),
)


def _derive_time_of_day(treatment: Treatment, parsed: ParsedScript) -> str:
    """Deterministic time-of-day derivation (doc s14 item 5): first match
    in setting text, then scene settings; period-radio default 'night'."""
    hay = " ".join(
        [treatment.setting] + [s.setting for s in parsed.scenes]).casefold()
    for word, value in _TIME_OF_DAY_WORDS:
        if word in hay:
            return value
    return "night"


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------

def run_scifi_news_pro_episode(
    *,
    payload: "dict[str, Any]",
    pack: Any,
    resolved: dict,
    led: Any,
    meta: dict,
    creative_fn: Callable[..., str],
    technical_fn: Callable[..., str],
    slot_scheduler: Any,
    source_bank_row: Any,
    episode_root: Any,
    episode_id: str,
) -> NewsProTailParts:
    """Produce one proof-backed story with target-independent topology."""
    del episode_root, episode_id
    # The act count is validated where it is used, by `_build_envelope`,
    # against the real topology range.
    n_max = max(1, int(resolved["num_characters"]))
    creative_model = str(resolved["creative_writing_model"])
    technical_model = str(resolved["technical_model"])
    seed = _resolve_seed()
    rng = random.Random(seed)
    meta["episode_seed"] = seed
    _OTRWD.stamp_contract(meta, owner="scifi_news_pro")

    # Imported here, not at module scope, matching this file's existing
    # convention for the casting module (see `_stamp_cast_contract`).
    from . import _otr_casting as _OTRCAST

    # THE CAMEO IS DECIDED HERE, ONCE, BEFORE ANY AUTHORING.
    #
    # It has to be this early because this lane derives its cast FROM the
    # finished script and then gates on it: the assembly check demands the
    # speaker set equal the cast rows. A cameo injected after the script is
    # written cannot pass that gate, so the only place the decision can live is
    # in front of the prompts that produce the script.
    cameo = _OTRCAST.resolve_lemmy_cameo(
        getattr(source_bank_row, "source_bank_id", ""),
        resolved.get("lemmy_force"),
        language_iso=_EPLANG.iso_from_meta(meta),
    )
    meta["lemmy_roll_receipt"] = cameo.to_meta()
    # DURABLE, not best-effort: the receipt is the only record that the roll was
    # spent at all, and a lost one is indistinguishable from a roll that never
    # happened -- the exact ambiguity chunk A existed to close.
    require_ledger_save(led, "the LEMMY roll receipt")
    # `Ledger.save()` rebinds `led.data`, and this module warns against retained
    # aliases, so reacquire META rather than keep writing through the old
    # mapping. `f2` is deliberately NOT touched here: it is a fresh dict built
    # further down and attached via `meta["scifi_news_pro"] = f2`, so binding it
    # to the ledger accessor at this point would be dead and misleading.
    meta = _ledger_meta(led)
    # The news source stays as published; the new story is authored in the
    # selected language. The writer validated and stamped the row before
    # dispatching this lane, so an unknown stamp here is corruption and raises.
    language_instruction = _EPLANG.native_authoring_instruction(meta)
    receipts: "list[dict[str, Any]]" = []

    def receipt(pass_id, model_id, attempts, temp, tokens, *, trace=()):
        row = {
            "pass_id": pass_id, "model_id": model_id,
            "attempts": attempts, "temp": temp,
            "status": "completed",
        }
        if tokens is None:
            row["output_budget_mode"] = "provider_capacity"
            row["requested_max_new_tokens"] = None
        else:
            row["max_new_tokens"] = tokens
        if trace:
            _validate_attempt_sequence(pass_id, trace)
            row["attempt_trace"] = [_attempt_payload(value) for value in trace]
        receipts.append(row)

    f2: "dict[str, Any]" = {
        "schema_version": _SCHEMA_VERSION,
        "seed": seed,
        "notes": [
            "Every target uses one fixed story-construction topology.",
            "Requested and actual words are telemetry only.",
        ],
    }
    meta["scifi_news_pro"] = f2
    meta["news"] = None

    source_preview = _build_source_preview(payload)
    dossier, dropped, source_coverage, dossier_calls = (
        _extract_complete_source_dossier(
            technical_fn,
            pack,
            payload,
            slot_scheduler=slot_scheduler,
            news_seed_receipt=(
                meta.get("news_seed")
                if isinstance(meta.get("news_seed"), Mapping)
                else None
            ),
        )
    )
    receipt("dossier", technical_model, dossier_calls,
            _TEMP["dossier"], _MAX_NEW_TOKENS["dossier"])
    provenance = {
        key: str(payload.get(key) or "")
        for key in ("headline", "source", "date", "link")
    }
    f2["source_coverage"] = source_coverage
    f2["dossier"] = {
        **dossier.model_dump(), "provenance": provenance,
        "dropped_entities": dropped,
    }

    cards, stance = _deal(rng, _load_frame_deck())
    f2["cards_dealt"] = [dict(card) for card in cards]
    f2["stance"] = dict(stance)

    # PERSIST THE DEAL BEFORE ANY PASS THAT CAN DIE ON IT.
    #
    # `seed`, `cards_dealt` and `stance` were written into `meta["scifi_news_pro"]` in
    # memory and the ledger was not saved again until the whole pipeline had
    # finished -- so an episode that died in the SCRIPT pass recorded none of
    # them. Three consecutive `scifi_news_pro` failures on 2026-08-12 were
    # therefore UNREPRODUCIBLE: the on-disk ledger had no `scifi_news_pro` block, the
    # exception message did not carry the deal, and nothing logged it. We could
    # not even say which of the 14 frame cards or 6 stances had been dealt.
    #
    # That is the same defect class as a truncated traceback: the failure path
    # discards the evidence needed to diagnose it. It also blocks the one thing
    # the review panel asked for -- holding the deal constant while varying one
    # input -- because you cannot hold constant what a failed run never wrote
    # down.
    #
    # Logged as well as saved: a leg that dies before `obs_publish` still leaves
    # its deal in the server log, which is where a stuck run gets read first.
    log.info(
        "[scifi_news_pro] deal: seed=%s frame_card=%r stance=%r",
        seed,
        cards[0].get("name") if cards else None,
        stance.get("name") if isinstance(stance, Mapping) else stance,
    )
    # CHECK THE RETURN. `Ledger.save()` returns the path on success and **None
    # on failure, and never raises** -- so an unchecked call is a receipt that
    # can silently not happen, which is precisely the defect this block exists
    # to fix. The episode is still renderable without the receipt, so this warns
    # rather than raising; killing an episode over a diagnostic would be a worse
    # trade than losing the diagnostic. The log line above already carries the
    # deal, so a failed save degrades to log-only rather than to nothing.
    if led.save() is None:
        log.warning(
            "[scifi_news_pro] the deal receipt did NOT persist -- if this leg "
            "dies later, seed=%s / frame_card=%r / stance=%r are recoverable "
            "only from the line above, not from the ledger",
            seed,
            cards[0].get("name") if cards else None,
            stance.get("name") if isinstance(stance, Mapping) else stance,
        )
    fn, box = _counting(creative_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_pitch"):
        pitch = _pass_pitch(fn, pack, dossier, cards, stance, n_max=n_max,
                            language_instruction=language_instruction)
    receipt("pitch", creative_model, box["calls"],
            _TEMP["pitch"], None)
    f2["pitch"] = pitch.model_dump()

    fn, box = _counting(creative_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_treatment"):
        treatment = _pass_treatment(
            fn, pack, dossier, pitch, stance, n_max=n_max,
            provenance=provenance, digest=source_preview, decision=cameo,
            language_instruction=language_instruction,
        )
    # Identity is Python's, the stake is the model's. Runs on the ACCEPTED
    # treatment, before anything downstream reads a cast name.
    treatment = _normalize_lemmy_shape(treatment, cameo)
    receipt("treatment", creative_model, box["calls"],
            _TEMP["treatment"], None)
    cast_names = [shape.name for shape in treatment.cast_shapes]
    meta["num_characters_locked"] = len(cast_names)

    # WHAT WILL THIS SCRIPT ACTUALLY CALL THESE PEOPLE? Asked once, of the
    # model that just invented them, before a single line is written. Costs
    # one small local call and saves the ladder from rejecting "DR. CHEN" as
    # a stranger four attempts running (PBUG-20260824-01).
    fn, box = _counting(technical_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_cast_aliases"):
        cast_aliases = _pass_cast_aliases(
            fn, pack, treatment, language_instruction=language_instruction)
    if box["calls"]:
        receipt("cast_aliases", technical_model, box["calls"], 0.10, None)
    f2["cast_aliases"] = {k: list(v) for k, v in cast_aliases.items()}

    # HOW THIS LANGUAGE WRITES THE SOURCE'S NAMES. One small technical call,
    # only for a script that transliterates them (Hindi, Japanese, Mandarin),
    # only when
    # the dossier has names to check the close for; the spellings go to the
    # close's prompt and to its source check (PBUG-20260929-06).
    language_iso = _EPLANG.iso_from_meta(meta)
    native_names: "dict[str, list[str]]" = {}
    if language_iso in _NATIVE_SCRIPT_ISOS and _news_read_source_anchors(dossier):
        language_row = _EPLANG.row_by_iso(language_iso)
        fn, box = _counting(technical_fn)
        with _helper_ctx(slot_scheduler, "scifi_news_pro_native_names"):
            native_names = _pass_native_names(
                fn, dossier, provenance,
                language_label=getattr(language_row, "label", "") or language_iso,
                language_instruction=language_instruction)
        if box["calls"]:
            receipt("native_names", technical_model, box["calls"], 0.10, None)
        f2["native_names"] = {k: list(v) for k, v in native_names.items()}

    fn, box = _counting(technical_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_news_read"):
        read = _pass_news_read(
            fn, pack, dossier, provenance, source_preview, cast_names,
            language_instruction=language_instruction,
            language_iso=language_iso,
            native_names=native_names,
        )
    receipt("news_read", technical_model, box["calls"], 0.20, None)
    treatment = treatment.model_copy(
        update={"news_close_read": read.news_close_read}
    )
    envelope = _build_envelope(int(resolved["act_count"]))
    # Standing ruling #3: this guard must not be deleted.
    # The envelope was just built, so this asserts _build_envelope is
    # self-consistent -- rebuilt from its own scene_count it equals itself --
    # and fails closed as final_draft the day that stops being true.
    _validate_scene_envelope(envelope)
    f2["episode_shape"] = {
        "act_count": int(resolved["act_count"]),
        "suggested_scenes": envelope.scene_count,
        "gating": False,
    }
    fn, box = _counting(creative_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_script"):
        script_text, parsed, p3_meta = _pass_script(
            fn, pack, treatment, source_preview, envelope, cast_names,
            cast_aliases,
            context_cap_fn=_creative_context_cap_fn(slot_scheduler),
            language_instruction=language_instruction,
        )
    p3_attempts = tuple(p3_meta["attempt_trace"])
    if box["calls"] != len(p3_attempts):
        raise NewsProScriptError("script", "P3 attempt/call count drift")
    receipt(
        "script", creative_model, box["calls"], _TEMP["script"],
        None, trace=p3_attempts,
    )

    with _helper_ctx(slot_scheduler, "scifi_news_pro_same_story_safety"):
        script_text, parsed, treatment, safety = (
            _apply_fable_safety_cleanup(
                script_text, parsed, treatment,
                technical_fn=technical_fn,
            )
        )
    f2["safety_cleanup"] = safety
    f2["treatment"] = treatment.model_dump()
    final_draft = build_final_draft(
        script_text, parsed, treatment, p3_attempts=p3_attempts,
        salvaged=bool(p3_meta.get("salvaged")),
        speaker_aliases=cast_aliases,
    )
    _validate_selected_final_draft(final_draft, treatment=treatment)
    f2["final_draft"] = _final_draft_ledger_payload(final_draft)
    f2["parse"] = {
        "defects_by_attempt": p3_meta["defects_by_attempt"],
        "structural_retries": p3_meta["structural_retries"],
        "normalizations": list(final_draft.parsed.normalizations),
        # The resolution receipt is surfaced HERE rather than folded into
        # `normalizations`, because that field is SEALED and a receipt about
        # how a label resolved must never decide whether a seal matches.
        "speaker_resolutions": list(final_draft.parsed.speaker_resolutions),
        "attempt_trace": [_attempt_payload(value) for value in p3_attempts],
        # A SALVAGED EPISODE MUST NEVER READ AS A CLEAN ONE. These three are
        # the receipt that the ladder ran out of honest attempts and the lane
        # chose delivery over refusal, and exactly what it traded away.
        "salvaged": bool(p3_meta.get("salvaged")),
        "salvage_adopted_speakers": list(
            p3_meta.get("salvage_adopted_speakers", [])),
        "salvage_dropped_rows": list(
            p3_meta.get("salvage_dropped_rows", [])),
    }
    if p3_meta.get("salvaged"):
        log.warning(
            "[scifi_news_pro] SALVAGED episode: the markup ladder spent every "
            "attempt, so the best draft was accepted with %d adopted speaker(s) "
            "and %d dropped row(s). Adopted: %s",
            len(p3_meta.get("salvage_adopted_speakers", [])),
            len(p3_meta.get("salvage_dropped_rows", [])),
            p3_meta.get("salvage_adopted_speakers") or "(none)",
        )

    # ONE speaker list decides everything below it. `speaker_order` is the
    # script's truth and drives the cast rows; `casting_speakers` is the subset
    # the casting LLM is asked about, which excludes LEMMY on a cameo episode
    # because his voice is pinned from the profile and was never on the menu.
    # Computing these separately, or recomputing either one later, is how the
    # menu size, the prompt and the row count drift apart.
    speaker_order = _speakers_in_order(final_draft.parsed)
    cameo_in_play = bool(cameo.lemmy_hit)
    casting_speakers = ([s for s in speaker_order if not _is_lemmy(s)]
                        if cameo_in_play else list(speaker_order))
    reserved_presets = ({_POOLS.LEMMY_PROFILE["voice_preset"]}
                        if cameo_in_play else set())

    menu = _deal_voice_menu(len(casting_speakers), taken=reserved_presets)
    f2["casting_stock_dealt"] = [
        {"menu_id": item.menu_id, "gender": item.gender,
         "description": item.description}
        for item in menu.entries
    ]
    fn, box = _counting(technical_fn)
    with _helper_ctx(slot_scheduler, "scifi_news_pro_casting_voices"):
        casting = _pass_casting(fn, pack, final_draft, treatment, menu,
                                speakers=casting_speakers)
    receipt("casting", technical_model, box["calls"],
            _TEMP["casting_voices"], None)
    cast_rows = _assign_voices(casting, menu, rng, speaker_order, cameo)
    # Two characters never share a voice. The cameo's preset is withheld from
    # the menu, so this proves the withholding actually worked rather than
    # trusting it.
    _OTRCAST._assert_unique_bark_voices(cast_rows)
    f2["casting"] = [item.model_dump() for item in casting.cast]

    _assemble(
        led, final_draft, treatment, cast_rows, payload,
        owner_bank=source_bank_row.source_bank_id,
    )
    # `_assemble` saves incrementally and Ledger.save() rebinds `led.data`.
    # Reacquire the live mapping and preserve the complete-source receipt.
    _news_pro_meta(led)["source_coverage"] = source_coverage
    _stamp_cast_contract(
        led, resolved=resolved, source_bank_row=source_bank_row,
        decision=cameo,
    )
    if cameo.lemmy_hit:
        # The voice-slot receipt for the cameo row ONLY. Credits read the
        # speech signature from this key and nowhere else, so without it his
        # Cockney would be absent from the closing crawl even though it reached
        # the dialogue. No receipts are invented for any other row.
        lemmy_row = next(
            (row for row in (led.data.get("cast") or [])
             if isinstance(row, dict) and _is_lemmy(str(row.get("name") or ""))),
            None,
        )
        if lemmy_row is not None:
            signature = str(_POOLS.LEMMY_PROFILE["speech_signature"])
            slots = _ledger_meta(led).setdefault("cast_voice_slots", {})
            slots[str(lemmy_row.get("char_id") or "")] = {
                "gender": "male",
                "timbre": [],
                "role": "",
                "age_band": "",
                "speech_signature": signature,
            }
    delivery = _OTRWD.stamp_actual(
        led.data, stage="scifi_news_pro_assembled"
    )
    f2 = _news_pro_meta(led)
    f2["delivery_telemetry"] = delivery
    f2["pass_receipts"] = receipts
    # REQUIRED: the completed episode's receipts and every f2 field the
    # downstream consumers key on.
    require_ledger_save(led, "the scifi_news_pro pass receipts")
    f2 = _news_pro_meta(led)

    canon = _OTRC.episode_canon_from_outline_dict({
        "title": treatment.title,
        "premise": treatment.dramatic_question,
        "setting": treatment.setting,
        "time_of_day": _derive_time_of_day(treatment, final_draft.parsed),
        "sound_palette": [],
    })
    log.info(
        "[scifi_news_pro] fixed story complete: seed=%d cast=%d scenes=%d "
        "character_words=%d", seed, len(cast_names),
        len(final_draft.parsed.scenes),
        final_draft.parsed.character_word_count,
    )
    return NewsProTailParts(
        outline_view=NewsProOutlineView(
            premise=treatment.dramatic_question,
            title=treatment.title,
            setting=treatment.setting,
        ),
        canon=canon,
        final_title_override=final_draft.parsed.title,
        run_story_spine=False,
        refine_active=False,
        scifi_news_pro_meta=f2,
    )
