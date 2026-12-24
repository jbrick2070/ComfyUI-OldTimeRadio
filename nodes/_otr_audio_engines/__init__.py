"""Audio-engine registry package.

Exposes the registry primitives and imports every engine adapter so it
self-registers. Adding a new model = add an adapter module + one import line
here, and it appears in every dropdown for its role.
"""
from __future__ import annotations

from .base import (
    AudioEngineAdapter,
    pack_audio_batch,
    resolve_voice_ref_path,
)
from .registry import (
    AudioEngine,
    EngineUnusable,
    EngineUsabilityReason,
    assert_usable,
    default_engine_for_role,
    engines_for_role,
    get_engine,
    is_registered,
    register,
)

# Legacy defaults (byte-identical for their role).
from . import eng_bark, eng_kokoro, eng_musicgen  # noqa: E402,F401

# Opt-in engines (flag-gated; never a default).
from . import (  # noqa: E402,F401
    eng_chatterbox,
    eng_stable_audio_3,
)

# eng_indextts2 IS NOT IN THE REGISTRY PACKAGE (.comfyignore; SECURITY.md says
# so too). It starts its own worker process, outside the shared process module,
# and the registry's scan does not accept that; it also needs a separate Python
# environment and reference recordings a registry install does not have. There
# the file is absent, the engine does not register, and Cast Lock does not
# offer it.
try:
    from . import eng_indextts2  # noqa: E402,F401
except ImportError:
    pass

# Cloud/direct-API engines (dropdown-opt-in; never a default). ElevenLabs/Sonilo
# route through Comfy Partner nodes; Google TTS/Lyria are direct Gemini BYO API.
from . import (  # noqa: E402,F401
    eng_cloud_elevenlabs,
    eng_cloud_sonilo,
    eng_google_lyria,
    eng_google_tts,
)

__all__ = [
    "AudioEngine",
    "AudioEngineAdapter",
    "EngineUnusable",
    "EngineUsabilityReason",
    "assert_usable",
    "default_engine_for_role",
    "engines_for_role",
    "get_engine",
    "is_registered",
    "pack_audio_batch",
    "register",
    "resolve_voice_ref_path",
]
