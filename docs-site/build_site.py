"""Assemble the OTR documentation site from the guides the repo already ships.

The site has no copy of its own of any guide. Every page except the home page
is read at build time from README.md and apple/*.md, so the site cannot drift
from the repo: edit a guide and the next build carries the edit.

What this script does, in order:

1. Stages each page listed in PAGES into docs-site/_build/docs/ under a short
   name (apple/INSTALL.md -> install.md, README.md -> reference.md).
2. Rewrites relative links. A link to another staged page points at that page;
   a link to an image copies the image into the site; a link to anything else
   in the repo (code, a workflow, a log) points at the file on GitHub.
3. Writes the workflow gallery page from config/workflow_matrix.json and the
   thumbnails beside the saved workflows, so a new workflow shows up by itself.
4. Writes _build/mkdocs.yml, which inherits docs-site/mkdocs.yml and adds the
   navigation, then (with --serve or by default) runs MkDocs on it.

It refuses to build when a guide in the README's guide table is missing from
PAGES, so a new guide cannot be left off the site by accident.

Usage, from anywhere:
    python docs-site/build_site.py            # stage and build into docs-site/_site
    python docs-site/build_site.py --serve    # stage and preview at http://127.0.0.1:8001
    python docs-site/build_site.py --stage    # stage only
"""
from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

SITE_DIR = Path(__file__).resolve().parent
REPO = SITE_DIR.parent
BUILD = SITE_DIR / "_build"
DOCS = BUILD / "docs"
GITHUB = "https://github.com/jbrick2070/ComfyUI-OldTimeRadio"

# (section, nav title, repo path of the source, site file name)
PAGES = [
    (None, "Home", "docs-site/pages/index.md", "index.md"),
    ("Get started", "Install", "apple/INSTALL.md", "install.md"),
    ("Get started", "Install with an AI agent", "apple/AGENT_INSTALL.md", "agent-install.md"),
    ("Get started", "Your first episode", "apple/RUN.md", "first-episode.md"),
    ("Get started", "Which machine runs what", "apple/MACHINES.md", "machines.md"),
    ("Get started", "Workflow gallery", None, "workflows.md"),
    ("What it makes", "Story banks", "apple/BANKS.md", "banks.md"),
    ("What it makes", "Writers", "apple/WRITERS.md", "writers.md"),
    ("What it makes", "Voices", "apple/VOICES.md", "voices.md"),
    ("What it makes", "Music", "apple/MUSIC.md", "music.md"),
    ("What it makes", "Visual styles", "apple/STYLES.md", "styles.md"),
    ("What it makes", "Image engines", "apple/IMAGE_MODELS.md", "image-engines.md"),
    ("What it makes", "Video engines", "apple/VIDEO_MODELS.md", "video-engines.md"),
    ("What it makes", "The upscale step", "apple/UPSCALERS.md", "upscalers.md"),
    ("What it makes", "Languages", "apple/MULTILINGUAL.md", "languages.md"),
    ("Other machines", "Apple Silicon", "apple/MAC.md", "mac.md"),
    ("Other machines", "AMD", "apple/ROCM.md", "amd.md"),
    ("Other machines", "Renting a GPU", "apple/RUNPOD.md", "runpod.md"),
    ("Other machines", "A cloud writer", "apple/CLOUD.md", "cloud.md"),
    ("Build on it", "Adding to OTR", "apple/EXTENDING.md", "extending.md"),
    ("Build on it", "Preflight", "apple/PREFLIGHT.md", "preflight.md"),
    ("Build on it", "Adding a writer model", "apple/LLM_PREFLIGHT.md", "llm-preflight.md"),
    ("Reference", "The full README", "README.md", "reference.md"),
]

SITE_FOR_SOURCE = {src: dest for _, _, src, dest in PAGES if src}
# The gallery has no source file; the home page links to it by this name.
SITE_FOR_SOURCE["docs-site/pages/workflows.md"] = "workflows.md"
# Gallery headings, matched on the start of a workflow id, in page order. A
# workflow whose id matches none of them still appears, under GALLERY_OTHER.
GALLERY_GROUPS = [
    ("otr_8gb_", "NVIDIA, 8 GB"),
    ("otr_16gb_", "NVIDIA, 16 GB"),
    ("otr_24gb_", "NVIDIA, 24 GB and up"),
    ("otr_mac16_", "Apple Silicon, 16 GB"),
    ("otr_mac24_", "Apple Silicon, 24 GB and up"),
    ("otr_amd_", "AMD"),
    ("otr_cloud_", "Comfy Cloud (paid, optional)"),
    ("otr_google_", "Google Gemini (your own API key)"),
]
GALLERY_OTHER = "More workflows"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}

MD_LINK = re.compile(r"(!?\[[^\]\n]*\]\()(<[^>\n]+>|[^)\s]+)((?:\s+\"[^\"\n]*\")?\))")
REF_DEF = re.compile(r"^(\s{0,3}\[[^\]\n]+\]:\s+)(\S+)(.*)$", re.MULTILINE)
HTML_ATTR = re.compile(r"""(\s(?:href|src)=")([^"]+)(")""")
FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})")


class LinkRewriter:
    """Maps one source file's relative links onto the built site."""

    def __init__(self, source: str, dest: str):
        self.source = source
        self.base = posixpath.dirname(source)
        # MkDocs serves each page as a folder (install.md -> install/) and rewrites
        # Markdown links to match, but it leaves raw HTML alone. HTML links are
        # therefore written in their final served form, relative to the page.
        self.html_prefix = "" if dest == "index.md" else "../"
        self.missing: list[str] = []

    def served(self, site_file: str) -> str:
        """The served URL of a site file, relative to this page, for raw HTML."""
        if site_file.endswith(".md"):
            site_file = "" if site_file == "index.md" else site_file[:-3] + "/"
        return self.html_prefix + site_file

    def rewrite(self, target: str, in_html: bool = False) -> str:
        bare = target[1:-1] if target.startswith("<") and target.endswith(">") else target
        if not bare or bare.startswith(("#", "/", "http://", "https://", "mailto:", "data:")):
            return target
        path, sep, anchor = bare.partition("#")
        path, qsep, query = path.partition("?")
        if not path:
            return target
        resolved = posixpath.normpath(posixpath.join(self.base, path))
        if resolved == ".." or resolved.startswith("../"):
            return target
        suffix = (f"{qsep}{query}" if qsep else "") + (f"{sep}{anchor}" if sep else "")
        if resolved in SITE_FOR_SOURCE:
            site_file = SITE_FOR_SOURCE[resolved]
            return (self.served(site_file) if in_html else site_file) + suffix
        on_disk = REPO / resolved
        if on_disk.suffix.lower() in IMAGE_SUFFIXES and on_disk.is_file():
            dest = DOCS / "img" / resolved
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(on_disk, dest)
            site_file = "img/" + resolved
            return self.served(site_file) if in_html else site_file
        if not on_disk.exists():
            self.missing.append(resolved)
        kind = "tree" if on_disk.is_dir() else "blob"
        return f"{GITHUB}/{kind}/main/{resolved}{suffix}"


def rewrite_markdown(text: str, source: str, dest: str) -> tuple[str, list[str]]:
    rewriter = LinkRewriter(source, dest)
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        match = FENCE.match(line)
        if fence:
            # A closing fence is the same character, at least as long, and nothing after it.
            closer = match and match.group(2)[0] == fence[0] and len(match.group(2)) >= len(fence)
            if closer and not line[match.end():].strip():
                fence = None
            out.append(line)
            continue
        if match:
            fence = match.group(2)
            out.append(line)
            continue
        line = MD_LINK.sub(lambda m: m.group(1) + rewriter.rewrite(m.group(2)) + m.group(3), line)
        line = HTML_ATTR.sub(lambda m: m.group(1) + rewriter.rewrite(m.group(2), True) + m.group(3), line)
        line = REF_DEF.sub(lambda m: m.group(1) + rewriter.rewrite(m.group(2)) + m.group(3), line)
        out.append(line)
    return "".join(out), rewriter.missing


def readme_guides() -> list[str]:
    """The guides the README's own guide table lists, as repo paths."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    heading = "## The guides that ship with it"
    if heading not in readme:
        sys.exit(f"README.md has no '{heading}' section; update readme_guides() in docs-site/build_site.py.")
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
    # Accepts apple/X.md, ./apple/X.md and either with an #anchor.
    guides = re.findall(r"^\|\s*\[[^\]]+\]\((?:\./)?(apple/[^)#]+\.md)(?:#[^)]*)?\)", section, re.MULTILINE)
    if not guides:
        sys.exit("README.md's guide table lists no guides; update readme_guides() in docs-site/build_site.py.")
    return guides


def gallery_page() -> str:
    matrix = json.loads((REPO / "config/workflow_matrix.json").read_text(encoding="utf-8"))
    thumbs = DOCS / "img" / "workflows"
    thumbs.mkdir(parents=True, exist_ok=True)

    def card(workflow_id: str, text: str) -> str:
        jpg = REPO / "workflows" / f"{workflow_id}.jpg"
        image = ""
        if jpg.is_file():
            shutil.copyfile(jpg, thumbs / jpg.name)
            # Raw HTML on the page served at workflows/, so the path climbs one level.
            image = f'<img src="../img/workflows/{jpg.name}" alt="" loading="lazy">'
        link = f"{GITHUB}/blob/main/workflows/{workflow_id}.json"
        return (
            f'<div class="otr-card">{image}<div class="otr-card-body">'
            f'<a class="otr-card-id" href="{link}"><code>{workflow_id}</code></a>'
            f"<p>{html.escape(text)}</p></div></div>"
        )

    groups: dict[str, list[str]] = {heading: [] for _, heading in GALLERY_GROUPS}
    groups[GALLERY_OTHER] = []
    for row in matrix["rows"]:
        if not row.get("ships"):
            continue
        heading = next((h for prefix, h in GALLERY_GROUPS if row["id"].startswith(prefix)), GALLERY_OTHER)
        groups[heading].append(card(row["id"], row["display_name"]))
    groups = {heading: cards for heading, cards in groups.items() if cards}

    lines = [
        "# Workflow gallery",
        "",
        "Every saved workflow the pack ships, with the card it shows in ComfyUI's template",
        "browser (**Workflow -> Browse Templates -> Extensions -> Old-Time Radio**). The",
        "per-machine workflows are the default graph with the dropdowns already set for that",
        "machine. On NVIDIA you can start from the default graph and grow into these; on an",
        "Apple Silicon Mac, start from an `otr_mac16_` workflow. Each name links to the",
        "workflow file on GitHub.",
        "",
        "This page is written from `config/workflow_matrix.json` each time the site builds,",
        "so it always matches what ships.",
        "",
        "## Start here",
        "",
        '<div class="otr-grid">',
        card("otr_canonical", "The default workflow. Every dropdown already holds a working "
             "value, and the ones set to roll pick for themselves. Install the pack, open it, press Run."),
        card("otr_app", "The same workflow opened as an app: a simple form for language, acts, "
             "cast, story bank, style and models. Fill it in and press Run."),
        "</div>",
        "",
    ]
    for heading, cards in groups.items():
        lines += [f"## {heading}", "", '<div class="otr-grid">', *cards, "</div>", ""]
    return "\n".join(lines)


def write_config() -> None:
    nav: list = []
    sections: dict[str, list] = {}
    for section, title, _src, dest in PAGES:
        entry = {title: dest}
        if section is None:
            nav.append(entry)
            continue
        if section not in sections:
            sections[section] = []
            nav.append({section: sections[section]})
        sections[section].append(entry)
    config = {"INHERIT": "../mkdocs.yml", "docs_dir": "docs", "site_dir": "../_site", "nav": nav}
    # JSON is valid YAML, and it keeps this script free of a YAML dependency.
    (BUILD / "mkdocs.yml").write_text(json.dumps(config, indent=2), encoding="utf-8")


def stage() -> None:
    listed = {src for _, _, src, _ in PAGES if src}
    left_off = [g for g in readme_guides() if g not in listed]
    if left_off:
        sys.exit(
            "These guides are in the README's guide table but not on the site: "
            + ", ".join(left_off)
            + ". Add each one to PAGES in docs-site/build_site.py."
        )
    if BUILD.exists():
        shutil.rmtree(BUILD)
    DOCS.mkdir(parents=True)
    shutil.copytree(SITE_DIR / "pages" / "stylesheets", DOCS / "stylesheets")
    # The phone app's privacy page. The App Store listing and the app link to it,
    # so its address, storyster/privacy.html, must not change.
    (DOCS / "storyster").mkdir()
    shutil.copyfile(
        REPO / "planning/phone-story-app/writer-test/store/privacy.html",
        DOCS / "storyster" / "privacy.html",
    )
    # The video for Apple's App Review. The answer to Apple links to
    # storyster/review.html; no page of the site does.
    for name in ("review.html", "review.mp4"):
        shutil.copyfile(REPO / "planning/phone-story-app/writer-test/store" / name, DOCS / "storyster" / name)
    # The header logo and the browser-tab icon (named in docs-site/mkdocs.yml).
    (DOCS / "img" / "assets").mkdir(parents=True)
    shutil.copyfile(REPO / "assets" / "otr_icon_400.png", DOCS / "img" / "assets" / "otr_icon_400.png")

    missing: list[str] = []
    for _section, _title, src, dest in PAGES:
        if src is None:
            continue
        text = (REPO / src).read_text(encoding="utf-8")
        text, gone = rewrite_markdown(text, src, dest)
        missing += [f"{src} -> {g}" for g in gone]
        (DOCS / dest).write_text(text, encoding="utf-8")
    (DOCS / "workflows.md").write_text(gallery_page(), encoding="utf-8")
    write_config()
    for item in missing:
        print(f"note: link to a path that is not in the repo: {item}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true", help="stage the pages only")
    mode.add_argument("--serve", action="store_true", help="stage, then preview locally")
    args = parser.parse_args()

    stage()
    if args.stage:
        return
    config = str(BUILD / "mkdocs.yml")
    if args.serve:
        command = [sys.executable, "-m", "mkdocs", "serve", "-f", config, "-a", "127.0.0.1:8001"]
    else:
        command = [sys.executable, "-m", "mkdocs", "build", "-f", config]
    sys.exit(subprocess.call(command))


if __name__ == "__main__":
    main()
