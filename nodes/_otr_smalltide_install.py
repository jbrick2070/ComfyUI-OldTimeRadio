"""What the Qwen4 writer needs on disk, and whether this machine can run it.

The writer is Qwen4-35B-A3B run by SmallTide, a separate program
(``_otr_smalltide_backend`` starts and stops it). Three things are fetched the first
time it is used, each pinned here to one version, byte count and SHA-256:

* the SmallTide runtime, a 20 MB zip from its GitHub release (MIT);
* the model, ``RadixArk/Qwen4-35B-A3B-NVFP4`` (Apache 2.0, not gated);
* its draft model, ``RadixArk/Qwen4-35B-A3B-Dflash2`` (Apache 2.0, not gated).

THE RUNTIME IS A PROGRAM, NOT A WEIGHT. This is the one place the pack downloads
something it then runs, so the pin is absolute: the zip and the executable inside it
are both hashed, and the executable is hashed again before every start. No Python
from the model repositories is downloaded, and none is ever run.

SmallTide publishes no Linux x86-64 build. ``OTR_SMALLTIDE_DIR`` names a folder
holding your own build instead; then nothing is downloaded for the runtime and its
hash is yours to vouch for.

Import-light on purpose: stdlib only at module scope, because the queue-time
preflight and the dropdown both ask it questions.
"""
from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

try:
    from ._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat (sys.path) import
    from _otr_shared import env as otr_env  # type: ignore

log = logging.getLogger(__name__)

#: A folder with your own SmallTide build in it (Linux x86-64, or a test build).
RUNTIME_DIR_ENV = "OTR_SMALLTIDE_DIR"

RUNTIME_VERSION = "v0.4.4"
_RUNTIME_NAME = "smalltide-v0.4.4-windows-x64-cuda"
RUNTIME_ZIP = {
    "repo_id": "raspy135/SmallTide",
    "filename": _RUNTIME_NAME + ".zip",
    "url": ("https://github.com/raspy135/SmallTide/releases/download/v0.4.4/"
            + _RUNTIME_NAME + ".zip"),
    # The commit the v0.4.4 tag names.
    "commit": "75dfced0e3a93af78c3534fd0e5295abdc00c2dd",
    "size": 20_140_415,
    "sha256": "2d27fc4c9416929a29ef044615942151e5ee44548503f0b51a7a6f98fb90a4b6",
}
#: ``smalltide-cli.exe`` inside that zip.
EXECUTABLE_SHA256 = "a2357797f935a5ac9ea22fcf32d4b25ae616b27c45ca89dfd415e800a7d7d48a"

#: What is taken out of the zip, by exact name. Its helper scripts stay in it.
RUNTIME_MEMBERS = ("smalltide-cli.exe", "profiles/qwen4-35b-a3b-priors.json",
                   "LICENSE", "CREDITS.md", "LIMITATIONS.md", "README.md", "VERSION")

MODEL_REPO = "RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION = "b5e5f103d0413640b83981af5b9cb932fd0e6d53"
DRAFT_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"

#: (name, bytes, sha256). The repository's ``.py`` files are left out on purpose.
#: The Hub states the sha256 of its large files; the small ones were hashed from
#: copies whose git blob ids match the pinned revision (2026-12-30).
MODEL_FILES = (
    ("LICENSE", 11_544,
     "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"),
    ("README-tokenizer.md", 7_431,
     "2470b1f6cfb53ba6315270c97cf290e8cd5458a491cc5cd5a47c64709428df75"),
    ("README.md", 7_099,
     "d0d5ea8db615468f501e86ffd82161b54f0aa2dbccf68913ab9e245abe8bb969"),
    ("config.json", 26_083,
     "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7"),
    ("configuration.json", 29,
     "8fa209ef18ac53dea0c47cf8d6f4e92c907565a4971bee413c1772e314a251fa"),
    ("generation_config.json", 201,
     "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
    ("hf_quant_config.json", 19_278,
     "dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228"),
    ("model-00001-of-00011.safetensors", 4_320_101_152,
     "566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63"),
    ("model-00002-of-00011.safetensors", 4_320_101_160,
     "8cb0444328c504137fca8ade50c3b4a9f6220cdd94c4a41e25a0bd77d30d5ab5"),
    ("model-00003-of-00011.safetensors", 4_320_101_160,
     "af172e98b6e71431dcaf0ce3c54c418af3b5771703d15d6bb11c19e52de9d35a"),
    ("model-00004-of-00011.safetensors", 4_320_101_168,
     "082608a9178ef1ef898637e4efcdf538db94a22257f704cc9d359254e13950f3"),
    ("model-00005-of-00011.safetensors", 3_200_074_952,
     "8fbb9547980711d6650a4711561d72df9495c657912726d5c567cf24070a970b"),
    ("model-00006-of-00011.safetensors", 5_001_858_732,
     "ffb28872f4e6b7ded5d607543b3efe7a2e4227997cd6688b8d3a22da18c4899f"),
    ("model-00007-of-00011.safetensors", 5_003_655_704,
     "a9c6ee89bdf9226257a667c6dde66d8a9ae981f1ae8282a8c8937439642b5bd3"),
    ("model-00008-of-00011.safetensors", 4_985_053_736,
     "44312db528b88f06f84f33a2b18a5c8635ecbfa9d56fbfb10ab4474d2564239d"),
    ("model-00009-of-00011.safetensors", 5_003_360_472,
     "268bd47f06b70c160ecd70a151e2ed5cc18c30af3c3b3f939b7841445fc8a307"),
    ("model-00010-of-00011.safetensors", 4_783_456_968,
     "090252248c2837f16c172572f091256ec74f6af20f6911c111b66f9273f3168e"),
    ("model-00011-of-00011.safetensors", 1_620_050_576,
     "367f88bb517355a26207ba4414cec3eca215340f5c0816bf7f2e21a9f29dade5"),
    ("model.safetensors.index.json", 13_708_825,
     "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c"),
    ("preprocessor_config.json", 476,
     "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"),
    ("processor_config.json", 132,
     "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af"),
    ("tiktoken.model", 4_827_458,
     "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"),
    ("tokenizer-compat/chat_template.jinja", 11_897,
     "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"),
    ("tokenizer-compat/merges.txt", 3_600_846,
     "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd"),
    ("tokenizer-compat/tokenizer.json", 13_305_274,
     "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    ("tokenizer-compat/tokenizer_config.json", 8_645,
     "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"),
    ("tokenizer-compat/vocab.json", 6_970_804,
     "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42"),
    ("tokenizer_config.json", 7_334,
     "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"),
    ("video_preprocessor_config.json", 471,
     "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a"),
)
DRAFT_FILES = (
    ("LICENSE", 11_539,
     "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea"),
    ("README.md", 3_950,
     "326c15966794cc99291f2d9236fdd29912b8cea5ef6c1b1098c8bac00447ce13"),
    ("config.json", 2_072,
     "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    ("model.safetensors", 790_326_352,
     "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
)

#: SmallTide repacks the experts into this file, once, on its first start.
EXPERT_PACK = "experts_nvfp4.stide"
EXPERT_PACK_BYTES = 18_161_504_256

#: Everything a first use downloads.
DOWNLOAD_BYTES = (RUNTIME_ZIP["size"] + sum(f[1] for f in MODEL_FILES)
                  + sum(f[1] for f in DRAFT_FILES))
_DISK_MARGIN_BYTES = 2 * 1024 ** 3
_DOWNLOAD_STALL_S = 60.0


class SmallTideInstallError(RuntimeError):
    """The writer's files could not be put in place, or this machine cannot run it."""


# --------------------------------------------------------------------------- #
# can this machine run it
# --------------------------------------------------------------------------- #

def cuda_index(device="") -> int:
    """The CUDA index a policy device names: ``cuda:1`` -> 1, a bare ``cuda`` or
    nothing -> the device ComfyUI itself uses."""
    text = str(device or "").strip().lower()
    if text.startswith("cuda:") and text[5:].isdigit():
        return int(text[5:])
    try:
        from comfy import model_management
        index = getattr(model_management.get_torch_device(), "index", None)
        return int(index) if index is not None else 0
    except Exception:  # noqa: BLE001 -- outside ComfyUI: the first card
        return 0


def own_runtime() -> "Path | None":
    """The folder ``OTR_SMALLTIDE_DIR`` names, or None when it is not set."""
    text = str(otr_env.get(RUNTIME_DIR_ENV, "") or "").strip()
    return Path(text) if text else None


#: Below this nothing can start: 3.1 GiB beside the experts (measured), and the
#: least they run with, 2 GiB. A card between this and 16 GB is slow, and is tried.
LEAST_VRAM_GIB = 5.2


def host_problem(device="") -> "str | None":
    """Why this machine cannot run the writer, in one sentence, or None.

    Asked before anything is downloaded and again before every start. It names only
    what cannot work at all; a card with little free memory is tried, not refused."""
    if own_runtime() is None:
        if sys.platform != "win32" or platform.machine().upper() not in ("AMD64", "X86_64"):
            return ("SmallTide, the program that runs Qwen4-35B-A3B, is published for "
                    "Windows x64 only; pick another writer, or build SmallTide yourself "
                    "and set %s to its folder" % RUNTIME_DIR_ENV)
    if str(device or "").strip().lower() in ("cpu", "mps"):
        return ("the Qwen4 writer runs on an NVIDIA card, and this workflow puts the "
                "writer on %s; pick another writer or device" % device)
    try:
        import torch
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return "the Qwen4 writer needs an NVIDIA card with CUDA; pick another writer"
        index = cuda_index(device)
        major = int(torch.cuda.get_device_capability(index)[0])
        if major < 8:
            return ("the Qwen4 writer needs an NVIDIA RTX 30 series (Ampere) card or "
                    "newer, and this one is a %s; pick another writer"
                    % torch.cuda.get_device_name(index))
        gib = torch.cuda.get_device_properties(index).total_memory / 1024 ** 3
        if gib < LEAST_VRAM_GIB:
            return ("the Qwen4 writer is meant for a 16 GB card and cannot start on this "
                    "one (%.0f GB); pick another writer" % gib)
    except Exception as exc:  # noqa: BLE001 -- an unreadable card is a real answer
        return "the graphics card could not be read (%s: %s)" % (type(exc).__name__, exc)
    return None


def is_16gb_nvidia_host() -> bool:
    """True on the machines this writer is the default for: a 16 GB NVIDIA card that
    can run it. Smaller and larger cards keep the writers their workflows name."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        gib = torch.cuda.get_device_properties(cuda_index()).total_memory / 1024 ** 3
    except Exception:  # noqa: BLE001 -- unreadable: not known to be one
        return False
    return 14.0 <= gib < 20.0 and host_problem() is None


# --------------------------------------------------------------------------- #
# where things are
# --------------------------------------------------------------------------- #

def _roots() -> list:
    try:
        from ._otr_llm_folder import llm_roots
    except ImportError:  # pragma: no cover -- flat import
        from _otr_llm_folder import llm_roots  # type: ignore
    return [Path(p) for p in llm_roots()]


def _in_place(folder: Path, files) -> bool:
    try:
        return all((folder / name).stat().st_size == size for name, size, _sha in files)
    except OSError:
        return False


def _folder(repo, files) -> "Path | None":
    """The folder this repository's files live in: a complete one in any LLM
    folder, else the place a download goes. The bare repository name, which is what
    ``hf download --local-dir`` guides use and never reads as a transformers model."""
    name = repo.split("/", 1)[1]
    roots = _roots()
    for root in roots:
        if _in_place(root / name, files):
            return root / name
    return roots[0] / name if roots else None


def model_dir() -> "Path | None":
    return _folder(MODEL_REPO, MODEL_FILES)


def draft_dir() -> "Path | None":
    return _folder(DRAFT_REPO, DRAFT_FILES)


def tokenizer_dir() -> "Path | None":
    folder = model_dir()
    return folder / "tokenizer-compat" if folder else None


def _executable_name() -> str:
    return "smalltide-cli.exe" if os.name == "nt" else "smalltide-cli"


def runtime_dir() -> "Path | None":
    """The folder holding the executable and its ``profiles`` folder."""
    own = own_runtime()
    if own is not None:
        return own
    roots = _roots()
    for root in roots:
        folder = root / "smalltide-runtime" / RUNTIME_VERSION / _RUNTIME_NAME
        if (folder / _executable_name()).is_file():
            return folder
    return (roots[0] / "smalltide-runtime" / RUNTIME_VERSION / _RUNTIME_NAME
            if roots else None)


def executable() -> "Path | None":
    folder = runtime_dir()
    return folder / _executable_name() if folder else None


def on_disk() -> bool:
    """True when nothing is left to download."""
    try:
        model, draft, exe = model_dir(), draft_dir(), executable()
        return bool(model and draft and exe and _in_place(model, MODEL_FILES)
                    and _in_place(draft, DRAFT_FILES) and exe.is_file())
    except Exception:  # noqa: BLE001 -- a dropdown question must never fail
        return False


# --------------------------------------------------------------------------- #
# putting them there
# --------------------------------------------------------------------------- #

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_executable() -> Path:
    """The executable, hashed now. Called before every start: a file changed since
    it was installed is refused, never run."""
    path = executable()
    if path is None or not path.is_file():
        raise SmallTideInstallError("the SmallTide program is not installed (%s)" % path)
    if own_runtime() is not None:
        log.info("[OTR.smalltide] using your own build from %s: %s (its hash is not "
                 "checked)", RUNTIME_DIR_ENV, path)
        return path
    actual = _sha256(path)
    if actual != EXECUTABLE_SHA256:
        raise SmallTideInstallError(
            "%s is not the SmallTide %s program this pack installed (sha256 %s, expected "
            "%s), so it was not started. Delete the folder %s and press Run again."
            % (path, RUNTIME_VERSION, actual, EXECUTABLE_SHA256, path.parent.parent))
    return path


def _missing_files(groups=None) -> list:
    """``(repo, revision, name, size, sha256, destination)`` for every absent file.
    ``groups`` is ``(repo, revision, files, folder)`` each; this writer's by default."""
    missing = []
    for repo, revision, files, folder in groups or (
            (MODEL_REPO, MODEL_REVISION, MODEL_FILES, model_dir()),
            (DRAFT_REPO, DRAFT_REVISION, DRAFT_FILES, draft_dir())):
        for name, size, sha in files:
            path = folder / name
            if not path.exists():
                missing.append((repo, revision, name, size, sha, path))
            elif path.stat().st_size != size:
                raise SmallTideInstallError(
                    "%s is %d bytes, and the pinned file is %d. It was left alone: move "
                    "or delete it, and press Run again to download it."
                    % (path, path.stat().st_size, size))
    return missing


def _check_disk(folder: Path, need: int):
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < need + _DISK_MARGIN_BYTES:
        raise SmallTideInstallError(
            "the Qwen4 writer needs %.0f GB more on the drive holding %s, and %.0f GB is "
            "free" % ((need + _DISK_MARGIN_BYTES) / 1e9, folder, free / 1e9))


def _fetch_from_hub(staging: Path):
    """The transport ``fetch_verified`` calls: huggingface_hub, into a folder beside
    the destination, so 48 GB is never held twice."""
    from ._otr_visual_assets import (
        VisualAssetError, _progress_tqdm, _resolve_transfer_token, _scrub_transfer_error)

    def fetch(spec, metadata, progress=None):
        from huggingface_hub import hf_hub_download
        kwargs = {"repo_id": spec["repo_id"], "filename": spec["filename"],
                  "revision": metadata["commit"], "local_dir": str(staging)}
        token = _resolve_transfer_token()
        if token:
            kwargs["token"] = token
        if progress is not None:
            kwargs["tqdm_class"] = _progress_tqdm(progress, metadata["size"])
        try:
            return hf_hub_download(**kwargs)
        except Exception as exc:  # noqa: BLE001 -- never leak a signed URL
            raise VisualAssetError(
                "the Qwen4 writer's download failed (%s) for %s/%s: %s"
                % (type(exc).__name__, spec["repo_id"], spec["filename"],
                   _scrub_transfer_error(exc))) from None
    return fetch


def _unpack_runtime(archive: Path, target: Path):
    """Unpack the runtime zip beside ``target`` and move it into place whole."""
    partial = target.with_name(target.name + ".partial-%d" % os.getpid())
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            for name in RUNTIME_MEMBERS:
                place = partial / _RUNTIME_NAME / name
                place.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open("%s/%s" % (_RUNTIME_NAME, name)) as source, \
                        open(place, "wb") as output:
                    shutil.copyfileobj(source, output)
        program = partial / _RUNTIME_NAME / _executable_name()
        if not program.is_file() or _sha256(program) != EXECUTABLE_SHA256:
            raise SmallTideInstallError(
                "%s does not hold the SmallTide program this pack pins" % archive)
        os.replace(partial, target)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def _bytes_in(folder: Path) -> int:
    total = 0
    for path in folder.iterdir():
        try:
            total += path.stat().st_size
        except OSError:                     # renamed between the two calls
            pass
    return total


def _fetch_runtime(staging: Path, cancel):
    """torch's downloader, watched. It takes no timeout and never looks at Cancel, so
    it runs on its own thread and this one stops waiting on a Cancel or a dead line."""
    def fetch(spec, metadata, progress=None):  # noqa: ARG001
        from torch.hub import download_url_to_file
        from ._otr_visual_asset_download import _check_cancel
        staging.mkdir(parents=True, exist_ok=True)
        path = staging / spec["filename"]
        outcome = []

        def transfer():
            try:
                download_url_to_file(RUNTIME_ZIP["url"], str(path),
                                     hash_prefix=metadata["sha256"], progress=False)
                outcome.append(None)
            except BaseException as exc:  # noqa: BLE001 -- raised below, by name
                outcome.append(exc)

        worker = threading.Thread(target=transfer, daemon=True,
                                  name="otr-smalltide-download")
        worker.start()
        size, moved = 0, time.monotonic()
        while True:
            worker.join(0.2)
            if outcome:
                break
            _check_cancel(cancel)
            now = _bytes_in(staging)
            if now != size:
                size, moved = now, time.monotonic()
            elif time.monotonic() - moved > _DOWNLOAD_STALL_S:
                raise SmallTideInstallError(
                    "the SmallTide download from github.com stopped sending data for "
                    "%.0f s; check the internet connection and press Run again"
                    % _DOWNLOAD_STALL_S)
        if outcome[0] is not None:
            raise SmallTideInstallError(
                "the SmallTide download from github.com failed (%s: %s); check the "
                "internet connection and press Run again"
                % (type(outcome[0]).__name__, outcome[0])) from None
        return path
    return fetch


def _install_runtime(cancel):
    from ._otr_visual_asset_download import fetch_verified

    folder = runtime_dir()
    base = folder.parent.parent             # <LLM root>/smalltide-runtime
    target = folder.parent                  # .../v0.4.4
    if target.exists():
        raise SmallTideInstallError(
            "%s exists but holds no SmallTide program; delete that folder and press Run "
            "again" % target)
    staging = base / ".download"

    log.info("[OTR.smalltide] downloading the SmallTide %s runtime (%.0f MB, MIT) from %s",
             RUNTIME_VERSION, RUNTIME_ZIP["size"] / 1e6, RUNTIME_ZIP["url"])
    archive = base / RUNTIME_ZIP["filename"]
    fetch_verified({"repo_id": RUNTIME_ZIP["repo_id"], "filename": RUNTIME_ZIP["filename"]},
                   archive,
                   {"commit": RUNTIME_ZIP["commit"], "size": RUNTIME_ZIP["size"],
                    "sha256": RUNTIME_ZIP["sha256"]},
                   fetch=_fetch_runtime(staging, cancel), cancel=cancel)
    if _sha256(archive) != RUNTIME_ZIP["sha256"]:   # one that was already there
        raise SmallTideInstallError("%s is not the pinned SmallTide release; delete it and "
                                    "press Run again" % archive)
    _unpack_runtime(archive, target)
    shutil.rmtree(staging, ignore_errors=True)
    log.info("[OTR.smalltide] installed %s", executable())


def ensure_installed(device="", *, cancel=None):
    """Everything the writer needs, on disk and verified. Called by the queue-time
    preflight, so a first run downloads before any stage starts, and again when the
    writer loads. With nothing missing it costs a few file lookups."""
    problem = host_problem(device)
    if problem:
        raise SmallTideInstallError(problem)
    if not _roots():
        raise SmallTideInstallError("ComfyUI has no LLM model folder to install the Qwen4 "
                                    "writer into")
    missing = _missing_files()
    program = executable()
    if own_runtime() is not None and not program.is_file():
        raise SmallTideInstallError("%s names %s, which has no %s in it"
                                    % (RUNTIME_DIR_ENV, program.parent, program.name))
    packed = (model_dir() / EXPERT_PACK).is_file()
    if not missing and program.is_file() and packed:
        return
    total = sum(item[3] for item in missing)
    # The first start writes the pack, also when there is nothing to download.
    _check_disk(model_dir(), total + (0 if packed else EXPERT_PACK_BYTES))
    if not program.is_file():
        _install_runtime(cancel)
    if not missing:
        return
    download(missing, model_dir().parent, cancel=cancel)
    if _missing_files():
        raise SmallTideInstallError("the Qwen4 writer's files are still incomplete after the "
                                    "download; press Run again to resume it")


def download(missing, base: Path, *, cancel=None):
    """Fetch and verify every ``_missing_files`` item. ``base`` is the LLM folder they
    go under; what is on its way sits beside them, so it moves without a copy."""
    from ._otr_visual_asset_download import fetch_verified
    total = sum(item[3] for item in missing)
    log.info("[OTR.smalltide] first use of the Qwen4 writer: downloading %d files, %.1f GB, "
             "into %s", len(missing), total / 1e9, base)
    try:
        from comfy.utils import ProgressBar
        bar = ProgressBar(1000)
    except Exception:  # noqa: BLE001 -- outside ComfyUI there is no bar to move
        bar = None
    done_before, reported = 0, [0.0]
    for repo, revision, name, size, sha, destination in missing:
        def progress(done, expected, _name=name, _before=done_before):
            if bar is not None:
                bar.update_absolute(min(990, 990 * (_before + done) // total))
            now = time.monotonic()
            if done in (0, expected) or now - reported[0] >= 5:
                reported[0] = now
                log.info("[OTR.smalltide] DOWNLOAD %s bytes=%d/%d, all files %.1f/%.1f GB",
                         _name, done, expected, (_before + done) / 1e9, total / 1e9)

        staging = base / ".otr-download" / repo.split("/", 1)[1]
        fetch_verified({"repo_id": repo, "filename": name}, destination,
                       {"commit": revision, "size": size, "sha256": sha},
                       fetch=_fetch_from_hub(staging), cancel=cancel, progress=progress)
        # Published by a hard link, so this frees the name and not the bytes.
        (staging / name).unlink(missing_ok=True)
        done_before += size
    shutil.rmtree(base / ".otr-download", ignore_errors=True)
    if bar is not None:
        bar.update_absolute(1000)
