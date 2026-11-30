"""Registry review findings, 2026-11-29."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_a_feed_body_that_names_a_file_is_not_opened(tmp_path):
    """feedparser opens a string that is not markup as a file or a URL."""
    import pytest

    from nodes import _otr_media_archive_sources as M

    feed = tmp_path / "private.xml"
    feed.write_text('<?xml version="1.0"?><rss version="2.0"><channel>'
                    "<title>Private</title><item><title>A local secret</title>"
                    "<link>https://example.com/secret</link>"
                    "<description>Read from disk.</description></item>"
                    "</channel></rss>", encoding="utf-8")
    with pytest.raises(M.MediaArchiveSourceError):
        M.parse_media_archive_feed(str(feed))


def test_the_refusal_dialog_shows_text_not_html():
    source = (REPO / "js" / "workflow_schema.js").read_text(encoding="utf-8")
    assert "box.textContent = msg" in source
    assert "dialog?.show?.(msg)" not in source
