"""Google Gemini TTS BYO-key adapter.

Direct Google API lane for character and announcer voice. This is not a Comfy
Cloud Partner node and it never routes through the Partner backend. The adapter
is explicit-selection-only, fail-loud, and uses the current Gemini Interactions
REST shape.

Import-time stays light: no Google SDK, NumPy, Torch, or network imports happen
at module scope.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import urllib.error
from typing import Optional

from .._otr_google_api.client import (
    GoogleAPIError,
    GoogleAPIKeyMissingError,
    resolve_api_key,
)
from .base import AudioEngineAdapter
from .registry import register

try:
    from .._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger("OTR")

#: Path on the shared Google client; the full URL (and its base-URL override)
#: is owned by ``_otr_google_api.client`` now that transport lives there.
_INTERACTIONS_PATH = "/v1beta/interactions"
# gemini-3.8-flash-tts is the default since 2026-09-26 (operator: "Flash TTS 3.8
# is the best, we should use it"); both 3.8 ids were read from the live model
# list that day and carry no preview token. The 3.1 and 2.5 ids stay selectable
# for saved graphs and env pins.
_DEFAULT_MODEL = "gemini-3.8-flash-tts"
_LOW_COST_RETRY_MODEL = "gemini-3.8-flash-lite-tts"
_TTS_TIMEOUT_S = 180.0
_SAMPLE_RATE = 24000

_SUPPORTED_MODELS = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-tts",
)

_SUPPORTED_VOICES = (
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus",
    "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
    "Umbriel", "Algieba", "Despina", "Erinome", "Algenib",
    "Rasalgethi", "Laomedeia", "Achernar", "Alnilam", "Schedar",
    "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
)

_ANNOUNCER_STYLE_BY_VOICE = {
    "Charon": "a polished British radio announcer style",
    "Sulafat": "a warm British radio announcer style",
}

_EMOTION_PREFIX_THRESHOLD = 0.15
_EMOTION_PREFIX = {
    "angry": "with controlled fury, clipped and tense",
    "afraid": "with audible fear, slightly breathless",
    "happy": "warmly and brightly",
    "sad": "quietly, with restrained grief",
    "disgusted": "with barely concealed contempt",
    "melancholic": "wistful and reflective",
    "surprised": "with a startled intake, then urgency",
    "calm": "",
}
_EMOTION_KEYS = tuple(_EMOTION_PREFIX)

_STAGE_TAGS = {
    "sighs": "[sighs]",
    "whispers": "[whispers]",
    "gasps": "[gasp]",
    "laughs": "[laughs]",
}
_PAREN_STAGE = re.compile(r"\((sighs|whispers|gasps|laughs)\)", re.IGNORECASE)
_BRACKET_STAGE = re.compile(r"\[(sighs|whispers|gasps|laughs|gasp)\]", re.IGNORECASE)


class GoogleTTSError(RuntimeError):
    """Raised for sanitized Google TTS invoke/response failures."""


def _api_key_env_names() -> tuple[str, ...]:
    return ("OTR_GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def _known_secret_values(extra=()) -> tuple[str, ...]:
    vals = []
    for name in _api_key_env_names():
        val = otr_env.get(name)
        if val:
            vals.append(str(val))
    vals.extend(str(v) for v in (extra or ()) if v)
    return tuple(v for v in vals if v)


def _redact(text, extra=()) -> str:
    out = str(text)
    for secret in _known_secret_values(extra):
        out = out.replace(secret, "<REDACTED>")
    return out


def _resolve_api_key() -> str:
    try:
        return resolve_api_key()
    except GoogleAPIKeyMissingError as exc:
        raise GoogleTTSError(
            "google_tts.generate_voice: missing Google API key; %s" % exc
        ) from exc


def _selected_model() -> str:
    model = (
        otr_env.get("OTR_GOOGLE_TTS_MODEL_ID")
        or otr_env.get("OTR_GOOGLE_TTS_MODEL")
        or _DEFAULT_MODEL
    )
    model = str(model).strip()
    if model not in _SUPPORTED_MODELS:
        raise ValueError(
            "google_tts.generate_voice: unsupported model %r; expected one of %r"
            % (model, _SUPPORTED_MODELS)
        )
    return model


def _models_to_try(model: str, *, allow_retry: bool = True) -> tuple[str, ...]:
    # Cache-active callers pass allow_retry=False to force single-model runs so
    # a fallback model cannot silently produce audio cached under the requested
    # model's key.
    if not allow_retry:
        return (model,)
    configured = str(otr_env.get("OTR_GOOGLE_TTS_RETRY_MODELS") or "").strip()
    if configured:
        raw = [m.strip() for m in configured.split(",") if m.strip()]
        unknown = [m for m in raw if m not in _SUPPORTED_MODELS]
        if unknown:
            raise ValueError(
                "google_tts.generate_voice: unsupported retry model(s) %r; "
                "expected one of %r" % (unknown, _SUPPORTED_MODELS)
            )
        return tuple(dict.fromkeys([model] + raw))

    enabled = otr_env.get("OTR_GOOGLE_TTS_ENABLE_MODEL_RETRY", "0") == "1"
    if not enabled:
        return (model,)
    return tuple(dict.fromkeys([model, _DEFAULT_MODEL, _LOW_COST_RETRY_MODEL]))


def _validate_voice(voice: str) -> str:
    voice = str(voice or "").strip()
    if not voice:
        raise ValueError(
            "google_tts.generate_voice: missing provider_voice_id; CastLock must "
            "stamp a Google voice id. NO FALLBACK."
        )
    if voice not in _SUPPORTED_VOICES:
        raise ValueError(
            "google_tts.generate_voice: unsupported voice %r; expected one of %r"
            % (voice, _SUPPORTED_VOICES)
        )
    return voice


def _interaction_payload(model: str, text: str, voice: str) -> dict:
    return {
        "model": model,
        "input": text,
        "response_format": {"type": "audio"},
        "generation_config": {
            "speech_config": [
                {"voice": voice},
            ],
        },
    }


#: Structured evidence fields the shared Google client attaches to a
#: classified exception. Carried across this adapter's own error wrapper so
#: the outermost caller can still classify on FIELDS rather than on text.
_EVIDENCE_FIELDS = (
    "http_status", "response_json", "raw_body", "retry_after_s",
    "failure_kind", "retryable", "code",
)


def _carry_evidence(target: BaseException, source: BaseException) -> BaseException:
    """Copy structured evidence from ``source`` onto ``target``.

    Wrapping an exception in a redacted adapter error is correct -- losing the
    HTTP status while doing it is not. A caller that cannot tell a 403 from a
    content refusal will report an infrastructure failure as a safety refusal.

    ``code`` is the cloud-floor stamp. Dropping it made every Google TTS
    failure look like an ordinary crash: the shared client stamped the
    inner ``GoogleAPIError``, this wrapper re-raised a bare
    ``GoogleTTSError`` with no cause, and ``cloud_line_floor_reason``
    returned empty -- one refused line dumped the paid role. Found 2026-09-16
    on the uncommitted floor pass.
    """
    for field in _EVIDENCE_FIELDS:
        if hasattr(source, field):
            setattr(target, field, getattr(source, field))
    if getattr(target, "__cause__", None) is None and source is not target:
        try:
            target.__cause__ = source
        except Exception:  # noqa: BLE001 -- a wrap must still raise the wrap
            pass
    return target


def _post_interaction(api_key: str, payload: dict) -> dict:
    """POST one Interactions request through the SHARED Google client.

    The shared client owns transport, best-effort error-body parsing, and
    structured evidence, so a refusal or a quota failure arrives with a
    status and a parsed body a caller can classify on.

    Retries stay with the caller: the model ladder in ``generate_voice`` is
    this adapter's retry policy, and a second one inside the client would
    double-POST a paid call.
    """
    from .._otr_google_api.client import post_json

    return post_json(
        _INTERACTIONS_PATH,
        payload,
        timeout_s=int(_TTS_TIMEOUT_S),
        _api_key=api_key,
    )


def _sample_rate_from(block: dict) -> int:
    raw = block.get("sample_rate", block.get("sampleRate", _SAMPLE_RATE))
    try:
        sample_rate = int(raw)
    except (TypeError, ValueError) as exc:
        raise GoogleTTSError(
            "Google TTS response audio sample_rate was not an integer"
        ) from exc
    if sample_rate <= 0:
        raise GoogleTTSError("Google TTS response audio sample_rate was invalid")
    return sample_rate


def _split_mime(mime_type: str) -> tuple[str, dict]:
    """``audio/l16;codec=pcm;rate=24000`` -> (``audio/l16``, {codec: pcm, rate: 24000}).

    The live endpoint answers with MIME PARAMETERS (measured 2026-09-19 on
    the first Google lane leg: gemini-2.5-flash-preview-tts returned exactly
    that string), so a bare equality check on the type would refuse every
    line. The rate parameter is the provider's own statement of the sample
    rate."""
    parts = [p.strip() for p in str(mime_type or "").split(";")]
    base = parts[0].lower() if parts else ""
    params: dict = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            params[k.strip().lower()] = v.strip().lower()
    return base, params


#: WAV container MIMEs. Gemini 3.8 Flash TTS answers `audio/wav` (measured
#: 2026-09-26: RIFF, 16-bit PCM, mono, 24000 Hz) where every earlier TTS model
#: answered raw `audio/l16`. The container is unwrapped after base64 decoding
#: and its header states the rate.
_WAV_MIMES = ("audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave")


def _audio_block(data: str, block: dict) -> dict:
    raw_mime = str(block.get("mime_type") or block.get("mimeType") or "")
    base, params = _split_mime(raw_mime)
    if base in _WAV_MIMES:
        # The WAV header is the authority on rate; a rate stated alongside it
        # (block field or MIME parameter) is carried so the unwrap can refuse
        # a disagreement instead of guessing.
        stated = None
        if "sample_rate" in block or "sampleRate" in block:
            stated = _sample_rate_from(block)
        elif "rate" in params:
            stated = _sample_rate_from({"sample_rate": params["rate"]})
        return {"data": data, "sample_rate": stated, "mime_type": "audio/wav"}
    if base and base not in ("audio/l16", "audio/pcm"):
        raise GoogleTTSError(
            "Google TTS response audio MIME %r is unsupported; expected audio/l16"
            % raw_mime
        )
    if "codec" in params and params["codec"] != "pcm":
        raise GoogleTTSError(
            "Google TTS response audio MIME %r names codec %r; expected pcm"
            % (raw_mime, params["codec"])
        )
    # Two places can state the rate: the block's own sample_rate field and
    # the MIME rate parameter. Neither is documented as authoritative, and a
    # mislabeled rate plays 1.5x fast and still passes the cache's mismatch
    # guard (codex), so when both are present they must agree.
    block_for_rate = dict(block)
    explicit = "sample_rate" in block or "sampleRate" in block
    if "rate" in params:
        if explicit:
            stated = _sample_rate_from(block)
            try:
                mime_rate = int(params["rate"])
            except ValueError as exc:
                raise GoogleTTSError(
                    "Google TTS response audio MIME rate %r is not an integer"
                    % params["rate"]) from exc
            if mime_rate != stated:
                raise GoogleTTSError(
                    "Google TTS response states two sample rates: block %d, "
                    "MIME %r -> %d. Refusing to guess." % (stated, raw_mime, mime_rate))
        else:
            block_for_rate["sample_rate"] = params["rate"]
    return {
        "data": data,
        "sample_rate": _sample_rate_from(block_for_rate),
        "mime_type": base or "audio/l16",
    }


def _extract_audio_data(response: dict) -> dict:
    if not isinstance(response, dict):
        raise GoogleTTSError("Google TTS response was not a JSON object")

    for key in ("output_audio", "outputAudio"):
        block = response.get(key)
        if isinstance(block, dict):
            data = block.get("data")
            if isinstance(data, str) and data.strip():
                return _audio_block(data, block)

    steps = response.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            content = step.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                data = block.get("data")
                kind = str(block.get("type") or "").lower()
                mime_type = str(
                    block.get("mime_type") or block.get("mimeType") or ""
                ).lower()
                if (
                    isinstance(data, str)
                    and data.strip()
                    and (kind == "audio" or mime_type.startswith("audio/"))
                ):
                    return _audio_block(data, block)

    # A 200 OK carrying no audio is how Gemini surfaces a CONTENT BLOCK on
    # this endpoint shape (`promptFeedback.blockReason`). Raising bare here
    # threw that away, so a genuine safety refusal reached callers as an
    # evidence-free error indistinguishable from an infrastructure hiccup.
    # http_status stays None: this is a completed body, not an HTTP fault.
    # The BODY decides the stamp -- policy fields are CONTENT_REFUSED; any
    # other paid-but-empty delivery is CORRUPT_OUTPUT. Either is job-scoped
    # so the voice floor can hold the slot. Unstamped, both dump the role.
    error = GoogleTTSError(
        "Google TTS response did not include audio data in output_audio, "
        "outputAudio, or steps[].content[]"
    )
    error.response_json = response
    error.http_status = None
    error.failure_kind = "empty_response"
    error.retryable = False
    try:
        from .._otr_shared.cloud_media_backend import (
            CloudErrorCode, is_content_policy_message)
        try:
            blob = json.dumps(response)
        except Exception:  # noqa: BLE001 -- unserializable body
            blob = str(response)
        if is_content_policy_message(blob):
            error.code = CloudErrorCode.CONTENT_REFUSED
        else:
            error.code = CloudErrorCode.CORRUPT_OUTPUT
    except Exception:  # noqa: BLE001 -- classification is never fatal
        pass
    raise error


def _pcm16le_to_audio(pcm: bytes, sample_rate: int = _SAMPLE_RATE) -> dict:
    if not pcm:
        raise GoogleTTSError("Google TTS response audio was empty")
    if len(pcm) % 2:
        raise GoogleTTSError("Google TTS PCM byte length is not 16-bit aligned")
    import numpy as np
    import torch

    arr = np.frombuffer(pcm, dtype="<i2").copy()
    wav_np = (arr.astype(np.float32) / 32768.0).reshape(1, 1, -1)
    return {"waveform": torch.from_numpy(wav_np), "sample_rate": sample_rate}


def _pcm16le_from_wav(raw: bytes, stated_rate) -> tuple:
    """(mono 16-bit little-endian PCM, sample rate) out of a WAV container.

    Refuses anything but uncompressed 16-bit PCM, and a rate stated outside
    the container that disagrees with its header. Stereo is averaged to mono,
    since every voice line downstream is one channel."""
    import io
    import wave

    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            channels = w.getnchannels()
            width = w.getsampwidth()
            rate = w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise GoogleTTSError(
            "Google TTS response audio was labelled WAV but is not a readable "
            "PCM WAV: %s" % exc) from exc
    if not frames:
        # A streamed WAV can carry a data-chunk size of 0 because the writer
        # did not know the length up front; `wave` then reads nothing. The
        # samples are simply the bytes after the data chunk's 8-byte header.
        at = raw.find(b"data", 12)
        if at >= 0:
            frames = raw[at + 8:]
    # A truncated body can end mid-frame; keep whole frames only, so the
    # decode below never sees a ragged buffer.
    frame_bytes = width * channels
    if frame_bytes > 0:
        frames = frames[:len(frames) - len(frames) % frame_bytes]
    if width != 2:
        raise GoogleTTSError(
            "Google TTS response WAV holds %d-byte samples; expected 16-bit PCM"
            % width)
    if channels not in (1, 2):
        raise GoogleTTSError(
            "Google TTS response WAV has %d channels; expected 1 or 2" % channels)
    if stated_rate is not None and int(stated_rate) != rate:
        raise GoogleTTSError(
            "Google TTS response states two sample rates: %d beside the WAV, "
            "%d in its header. Refusing to guess." % (int(stated_rate), rate))
    if channels == 2:
        import numpy as np
        pair = np.frombuffer(frames, dtype="<i2").reshape(-1, 2).astype(np.int32)
        frames = (pair.sum(axis=1) // 2).astype("<i2").tobytes()
    return frames, rate


def _audio_from_response(response: dict) -> dict:
    block = _extract_audio_data(response)
    try:
        raw = base64.b64decode(block["data"], validate=True)
    except Exception as exc:  # noqa: BLE001
        raise GoogleTTSError(
            "Google TTS response audio was not valid base64 PCM: %s" % exc
        ) from exc
    if block["mime_type"] == "audio/wav":
        pcm, rate = _pcm16le_from_wav(raw, block["sample_rate"])
        return _pcm16le_to_audio(pcm, rate)
    return _pcm16le_to_audio(raw, int(block["sample_rate"]))


def _preserve_stage_tags(text: str) -> tuple[str, dict[str, str]]:
    saved: dict[str, str] = {}

    def _save(tag: str) -> str:
        marker = "OTRGOOGLETAG%d" % len(saved)
        saved[marker] = tag
        return " %s " % marker

    def _paren(match):
        key = match.group(1).lower()
        return _save(_STAGE_TAGS[key])

    def _bracket(match):
        key = match.group(1).lower()
        tag = "[gasp]" if key == "gasp" else _STAGE_TAGS[key]
        return _save(tag)

    text = _PAREN_STAGE.sub(_paren, text or "")
    text = _BRACKET_STAGE.sub(_bracket, text)
    return text, saved


def _restore_stage_tags(text: str, saved: dict[str, str]) -> str:
    out = text or ""
    for marker, tag in saved.items():
        out = out.replace(marker, tag)
    return re.sub(r"\s+", " ", out).strip()


def _delivery_prefix(delivery_vector) -> str:
    if not isinstance(delivery_vector, dict):
        return ""
    scores = {}
    for key in _EMOTION_KEYS:
        if key == "calm":
            continue
        try:
            scores[key] = float(delivery_vector.get(key) or 0.0)
        except (TypeError, ValueError):
            scores[key] = 0.0
    if not scores:
        return ""
    emotion, score = max(scores.items(), key=lambda item: (item[1], item[0]))
    if score < _EMOTION_PREFIX_THRESHOLD:
        return ""
    return _EMOTION_PREFIX.get(emotion, "")


def _apply_delivery_prompt(text: str, delivery_vector) -> str:
    prefix = _delivery_prefix(delivery_vector)
    if not prefix:
        return text
    if str(text).lower().startswith("say "):
        return text
    return "Say %s: %s" % (prefix, text)


def _apply_voice_prompt(text: str, voice: str) -> str:
    style = _ANNOUNCER_STYLE_BY_VOICE.get(voice)
    if not style:
        return text
    text = str(text)
    # prepare_text may already have put an emotion in front; both are kept
    # (review, 2026-11-29: the announcer's style was dropped).
    for prefix in sorted(filter(None, _EMOTION_PREFIX.values()), key=len, reverse=True):
        lead = "Say %s: " % prefix
        if text.startswith(lead):
            return "Say in %s, %s: %s" % (style, prefix, text[len(lead):])
    if text.lower().startswith("say "):
        return text
    return "Say in %s: %s" % (style, text)


@register
class GoogleTTSVoice(AudioEngineAdapter):
    """Registered as ``google_tts``. Direct Google Gemini TTS, BYO key."""

    name = "google_tts"
    roles = ("char_voice", "announcer_voice")
    default_roles = ()
    commercial_clean = True
    interface = "per_line"
    sample_rate = _SAMPLE_RATE
    native = False
    cloud_catalog = "google"
    requires_voice_ref = False

    def cloud_selectors(self):
        model = _selected_model()
        return {self.name: {"model": _models_to_try(model, allow_retry=True)}}
    voice_ref_field = "provider_voice_id"
    voice_ref_kind = "provider_voice_id"
    missing_ref_fallback = None

    def prepare_text(self, text, delivery_vector=None):
        if not text or not str(text).strip():
            raise ValueError("google_tts.prepare_text: blank line")
        protected, saved = _preserve_stage_tags(str(text))
        from .._otr_script_prep import prepare_text as _neutral_prepare_text

        cleaned = _restore_stage_tags(_neutral_prepare_text(protected), saved)
        return _apply_delivery_prompt(cleaned, delivery_vector)

    def identity_params(self, *, resolved_voice_ref=None, resolved_model=None, **_kw) -> dict:
        """Call-time identity: the env-selected Gemini model + resolved voice.
        The wiring folds these into ResolvedVoiceRequest.provider_model_id and
        provider_voice_id so a Flash/Pro flip changes the cache key."""
        model = str(resolved_model) if resolved_model else _selected_model()
        return {
            "model": model,
            "provider_voice": str(resolved_voice_ref or ""),
        }

    def generate_voice(
        self, text, provider_voice_id, delivery_vector, seed,
        *, disable_retry: bool = False, resolved_model: Optional[str] = None,
    ):
        if not text or not str(text).strip():
            raise ValueError("google_tts.generate_voice: blank line")
        voice = _validate_voice(provider_voice_id)
        model = str(resolved_model) if resolved_model else _selected_model()
        api_key = _resolve_api_key()
        spoken = _apply_voice_prompt(str(text).strip(), voice)

        # Resolve the model ladder ONCE so the retry-log message and the
        # loop iteration are guaranteed to reference the same tuple.
        models = _models_to_try(model, allow_retry=not disable_retry)
        last_error = None
        for attempt, model_id in enumerate(models, start=1):
            payload = _interaction_payload(model_id, spoken, voice)
            try:
                response = _post_interaction(api_key, payload)
                return _audio_from_response(response)
            # GoogleAPIError is what the shared client raises now; the raw
            # urllib errors stay in the tuple because this seam's contract is
            # "ANY failure of this POST comes back redacted", and that
            # guarantee must not depend on which layer raised.
            except (GoogleAPIError, urllib.error.HTTPError,
                    urllib.error.URLError, json.JSONDecodeError,
                    UnicodeDecodeError, GoogleTTSError, ValueError) as exc:
                last_error = _carry_evidence(
                    GoogleTTSError(
                        "Google TTS request failed for model %s: %s"
                        % (model_id, _redact(exc, extra=(api_key,)))
                    ), exc)
                remaining = models[attempt:]  # local tuple; not a re-computed default
                if remaining:
                    next_model = remaining[0]
                    log.warning(
                        "[google_tts] model %s failed; retrying configured "
                        "Google TTS model %s",
                        model_id,
                        next_model,
                    )
                    continue
                break
        raise last_error or GoogleTTSError("Google TTS request failed")


__all__ = [
    "GoogleTTSError",
    "GoogleTTSVoice",
    "_EMOTION_PREFIX_THRESHOLD",
    "_SUPPORTED_MODELS",
    "_SUPPORTED_VOICES",
    "_interaction_payload",
]
