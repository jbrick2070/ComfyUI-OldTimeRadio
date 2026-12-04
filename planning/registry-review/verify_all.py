"""Consolidated read-only verification suite for ComfyUI-OldTimeRadio 2.3.72 Registry review.

Safe, offline, and secret-free:
- Never modifies tracked repository files.
- Strips credential-named environment variables in-process without reading them.
- Uses an isolated temporary directory removed on exit.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TMP = Path(__file__).resolve().parent / "_verify_tmp"


def _clean_env() -> None:
    for key in list(os.environ.keys()):
        if any(tok in key.upper() for tok in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH")):
            os.environ.pop(key, None)
    os.environ["OTR_TEST_MODE"] = "1"
    os.environ["OTR_SKIP_KOKORO_PREFETCH"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OTR_OUTPUT_DIR"] = str(TMP / "output")
    os.environ["OTR_GPU_LEASE_DIR"] = str(TMP / "lease")
    (TMP / "output").mkdir(parents=True, exist_ok=True)
    (TMP / "lease").mkdir(parents=True, exist_ok=True)


def _load_pack(pkg_name: str = "otr_verify_pkg"):
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(REPO / "__init__.py"),
        submodule_search_locations=[str(REPO)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def main() -> int:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        _clean_env()

        # 1. Shipped inventory & automated scanners
        import pathspec
        tracked = [
            p for p in subprocess.run(
                ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True
            ).stdout.split("\0") if p
        ]
        spec = pathspec.PathSpec.from_lines("gitwildmatch", (REPO / ".comfyignore").read_text(encoding="utf-8").splitlines())
        shipped = [p for p in tracked if not spec.match_file(p)]
        total_bytes = sum((REPO / p).stat().st_size for p in shipped)
        print(f"[inventory] tracked={len(tracked)} excluded={len(tracked)-len(shipped)} shipped={len(shipped)} bytes={total_bytes}")

        oracle = subprocess.run([sys.executable, str(REPO / "scripts" / "otr_registry_scan_oracle.py"), "--json"],
                                cwd=REPO, capture_output=True, text=True, check=False)
        print(f"[oracle] exit={oracle.returncode} findings={len(json.loads(oracle.stdout))}")

        # 2. Finding 1: feedparser string re-open of local files
        import feedparser
        local_xml = TMP / "probe_local.xml"
        local_xml.write_text(
            '<?xml version="1.0"?><rss version="2.0"><channel><title>REOPENED_LOCAL_FILE</title></channel></rss>',
            encoding="utf-8",
        )
        leaked_title = feedparser.parse(str(local_xml)).feed.get("title")
        safe_title = feedparser.parse(io.BytesIO(str(local_xml).encode("utf-8"))).feed.get("title")
        print(f"[finding-1 feedparser] str_reopen={leaked_title!r} bytesio_safe={safe_title!r}")

        # 3. Finding 2: /view-served shared state & ledger absolute paths
        pkg = _load_pack()
        rd = importlib.import_module("otr_verify_pkg.nodes._otr_video_engines.render_driver")
        led_mod = importlib.import_module("otr_verify_pkg.nodes._otr_ledger")
        paths_mod = importlib.import_module("otr_verify_pkg.nodes._otr_paths")
        ep_dir = paths_mod.otr_episodes_root() / "ep_verify"
        (ep_dir / "clips").mkdir(parents=True, exist_ok=True)
        (ep_dir / "audio").mkdir(parents=True, exist_ok=True)
        clip = ep_dir / "clips" / "c1.mp4"
        clip.write_bytes(b"00")
        manifest = rd.build_clip_manifest({
            "ledger": {"lines": [{"line_id": "b1", "start_s": 0.0}],
                       "video": {"canonical_canvas": {"fps": 25},
                                 "shots": [{"shot_id": "s1", "beat_id": "b1", "target_frames": 25}]}},
            "clips": {"s1": {"path": str(clip), "type": "video", "frame_count": 25}},
            "trace": [],
        }, episode_id="ep_verify")
        led_file = ep_dir / "audio" / "ep_verify_ledger.json"
        led_file.write_text("{}", encoding="utf-8")
        meta_paths = led_mod._build_meta_paths(led_file, "ep_verify")
        print(f"[finding-2 /view paths] manifest_abs={os.path.isabs(manifest['clips'][0]['path'])} "
              f"ledger_abs_keys={sum(1 for v in meta_paths.values() if isinstance(v, str) and os.path.isabs(v))}")

        # 4. Finding 3: Frontend dialog innerHTML sink
        import comfyui_frontend_package
        fe_root = Path(comfyui_frontend_package.__file__).parent
        has_innerhtml = any(
            "this.textElement.innerHTML=" in f.read_text(encoding="utf-8", errors="ignore")
            for f in fe_root.rglob("*.js")
        )
        print(f"[finding-3 dialog-xss] frontend_dialog_uses_innerHTML={has_innerhtml}")

        # 5. Finding 4: misaki vs _kokoro_backends spaCy predicate mismatch
        import misaki.en as m_en
        import spacy.util
        en_src = inspect.getsource(m_en.G2P.__init__)
        kb_src = (REPO / "nodes" / "_otr_audio_engines" / "_kokoro_backends.py").read_text(encoding="utf-8")
        print(f"[finding-4 spacy-pip] otr_uses_find_spec={'find_spec(\"en_core_web_sm\")' in kb_src} "
              f"misaki_calls_spacy_download={'spacy.cli.download' in en_src}")

        # 6. Finding 5: _otr_error_text redaction gaps
        et = importlib.import_module("otr_verify_pkg.nodes._otr_error_text")
        from pydantic import BaseModel, ValidationError
        class _ProbeModel(BaseModel):
            n: int
        pyd_leaked = False
        try:
            _ProbeModel(n=r"C:\Users\alice\secret.json")  # type: ignore[arg-type]
        except ValidationError as exc:
            et.redact_exception(exc)
            pyd_leaked = "alice" in str(exc)
        posix_leaked = "/storage/alice/x.safetensors" in et.redact_paths("missing /storage/alice/x.safetensors")
        win_space_leaked = "Secret Folder" in et.redact_paths(r"missing D:\My Studio\Secret Folder\x.mp4")
        print(f"[finding-5 redaction] pydantic_leaked={pyd_leaked} posix_storage_leaked={posix_leaked} win_space_leaked={win_space_leaked}")

        # 7. Finding 6: C:\ComfyUI-Models in voice_read_roots
        v_roots = [str(r) for r in paths_mod.voice_read_roots()]
        print(f"[finding-6 win-models-root] C_ComfyUI_Models_count={sum('comfyui-models' in r.lower() for r in v_roots)}")

        # 8. Packaging parity
        pyp = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
        from packaging.requirements import Requirement
        deps = [str(Requirement(d)) for d in pyp["project"]["dependencies"]]
        reqs = [str(Requirement(l.strip())) for l in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#")]
        print(f"[packaging] version={pyp['project']['version']} canonical_deps_equal={deps == reqs} ({len(deps)}) "
              f"nodes_equal={set(pkg.NODE_CLASS_MAPPINGS) == set(json.loads((REPO / 'node_list.json').read_text(encoding='utf-8')))}")
        return 0
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
