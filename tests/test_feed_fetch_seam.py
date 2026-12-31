"""Wave 5: the bounded `_otr_feed_fetch` seam, both hops.

Every test here is OFFLINE. The seam refuses loopback by design, so a local
test server is not available to us -- that is a real consequence of the address
policy, not an oversight. The transport-level tests therefore drive
`_request_once` with a fake connection, which is the correct level anyway: it
exercises the status / redirect / media-type / size / charset decisions without
depending on anyone's network.

The last class is the important one. The r3 finding is that network hardening
is NOT INHERITED -- hardening one caller leaves every other hop exactly as
exposed. `TestEveryHopRoutesThroughTheSeam` is the machine-checkable version of
that finding: it fails if any hop grows its own unbounded fetch again.
"""
from __future__ import annotations

import ast
import email.message
import ipaddress
import pathlib
import re
import sys
import types
import zlib

import pytest

from nodes import _otr_feed_fetch as ff

REPO = pathlib.Path(__file__).resolve().parents[1]

#: Captured before any fixture patches it, so a test can put the REAL address
#: policy back while keeping the fake transport.
_real_resolve_public = ff._resolve_public


# ---- AST helpers -----------------------------------------------------------
#
# The call-site guards below read the AST rather than grepping the text. The
# first version of this file grepped, and it failed against the comments that
# explain WHICH unbounded call was removed -- the guard cannot be allowed to
# fight the documentation of the thing it guards.

def _tree(module_name: str) -> ast.Module:
    return ast.parse(
        (REPO / "nodes" / module_name).read_text(encoding="utf-8"))


def _method_calls(tree: ast.Module, owner: str, attr: str) -> list:
    """Every ``owner.attr(...)`` call in the module."""
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr and isinstance(n.func.value, ast.Name)
            and n.func.value.id == owner]


def _plain_calls(tree: ast.Module, name: str) -> list:
    """Every bare ``name(...)`` call in the module."""
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == name]


# ---- fake transport --------------------------------------------------------

class _FakeResponse:
    def __init__(self, status, body=b"", content_type="application/rss+xml",
                 headers=None, reason="OK"):
        self.status = status
        self.reason = reason
        self._body = body
        self._offset = 0
        msg = email.message.Message()
        if content_type is not None:
            msg["Content-Type"] = content_type
        for key, value in (headers or {}).items():
            msg[key] = value
        self.headers = msg

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, amount=-1):
        if amount is None or amount < 0:
            amount = len(self._body) - self._offset
        chunk = self._body[self._offset:self._offset + amount]
        self._offset += len(chunk)
        return chunk


class _FakeConnection:
    """Records every request so a test can assert how many attempts were made."""

    log: list = []
    script: list = []

    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.sock = None

    def request(self, method, path, headers=None):
        type(self).log.append((self.host, path, dict(headers or {})))

    def getresponse(self):
        if not type(self).script:
            raise AssertionError("fake transport ran out of scripted responses")
        nxt = type(self).script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self):
        pass


@pytest.fixture
def transport(monkeypatch):
    """Route the seam at a scripted fake connection, address checks intact."""
    _FakeConnection.log = []
    _FakeConnection.script = []
    monkeypatch.setattr(ff.http.client, "HTTPSConnection", _FakeConnection)
    monkeypatch.setattr(ff, "_resolve_public",
                        lambda url, host, port, deadline: [
                            (2, 1, 6, "", ("93.184.216.34", port))])
    monkeypatch.setattr(ff, "_connect",
                        lambda url, infos, host, deadline: object())
    monkeypatch.setattr(ff.time, "sleep", lambda _s: None)
    return _FakeConnection


# The fused tokens are byte-observed in production logs. Raw feed tags were
# recoverable for NASA, the MIT LLM article, and MIT AMR; the older School of
# Engineering fragment was not retained, so that row reconstructs the same
# logged text boundary with an allowlisted block pair.
_PRODUCTION_RSS_BLOCK_BOUNDARIES = (
    pytest.param(
        'Field of Martian Polygons</div><div class="hds-credits">NASA/JPL-',
        "Field of Martian Polygons NASA/JPL-",
        "Field of Martian PolygonsNASA/JPL-",
        id="martian-polygons",
    ),
    pytest.param(
        "and the School of</DIV><DIV>Engineering",
        "and the School of Engineering",
        "and the School ofEngineering",
        id="school-of-engineering",
    ),
    pytest.param(
        'what you\'re doing.</p><p dir="ltr">Let\'s see',
        "what you're doing. Let's see",
        "what you're doing.Let's see",
        id="doing-lets",
    ),
    pytest.param(
        "(AMR).</p><p>The researchers",
        "(AMR). The researchers",
        "(AMR).The researchers",
        id="amr-researchers",
    ),
)


class TestRssFragmentTextExtraction:
    def test_select_rss_content_counts_raw_rows_and_chooses_longest_stably(
            self):
        from nodes import story_orchestrator as so

        long_fragment = "<p>" + ("long body " * 20) + "</p>"
        same_length = "<div>" + ("long body " * 20) + "</div>"
        entry = {
            "content": [
                None,
                {"value": 17},
                {},
                {"value": "<p>short</p>"},
                {"value": long_fragment},
                {"value": same_length},
            ]
        }

        text, index, count = so._select_rss_content(entry)

        assert text == so._extract_rss_fragment_text(long_fragment)
        assert (index, count) == (4, 6)
        assert so._select_rss_content({"content": None}) == ("", None, 0)
        assert so._select_rss_content({"content": "not-a-list"}) == (
            "", None, 0,
        )

    def test_select_rss_content_treats_one_extractor_failure_as_empty(
            self, monkeypatch):
        from nodes import story_orchestrator as so

        real_extract = so._extract_rss_fragment_text

        def extract(value):
            if value == "broken":
                raise ValueError("malformed fragment")
            return real_extract(value)

        monkeypatch.setattr(so, "_extract_rss_fragment_text", extract)
        assert so._select_rss_content({
            "content": [
                {"value": "broken"},
                {"value": "<p>usable later row</p>"},
            ]
        }) == ("usable later row", 1, 2)

    @pytest.mark.parametrize(
        "rss,article,summary,link,expected_text,expected_route",
        (
            ("r" * 9, "a" * 8, "s" * 7, "https://e.invalid", "r" * 9, "rss_full"),
            ("r" * 8, "a" * 9, "s" * 7, "https://e.invalid", "a" * 9, "url_scrape"),
            ("r" * 7, "a" * 8, "s" * 9, "https://e.invalid", "s" * 9, "summary_fallback"),
            ("r" * 7, "", "s" * 9, "", "s" * 9, "summary_only"),
            ("same", "same", "same", "https://e.invalid", "same", "rss_full"),
            ("r" * 299, "", "s" * 10, "https://e.invalid", "r" * 299, "rss_full"),
        ),
    )
    def test_select_news_body_prefers_completeness_then_stable_route(
            self, rss, article, summary, link, expected_text, expected_route):
        from nodes import story_orchestrator as so

        assert so._select_news_body(
            {"rss_full": rss, "summary": summary, "link": link},
            article,
        ) == (expected_text, expected_route)

    @pytest.mark.parametrize("rss_chars,page_chars,route", (
        (4400, 5000, "rss_full"),     # whole article; the page adds clutter
        (2500, 5000, "rss_full"),
        (1900, 5000, "url_scrape"),   # a teaser
        (300, 450, "url_scrape"),     # too thin to stand on its own
    ))
    def test_a_whole_feed_article_beats_a_longer_page(
            self, rss_chars, page_chars, route):
        from nodes import story_orchestrator as so

        body, chosen = so._select_news_body(
            {"rss_full": "r" * rss_chars, "summary": "s" * 90,
             "link": "https://e.invalid"},
            "a" * page_chars,
        )
        assert chosen == route
        assert body[0] == ("r" if route == "rss_full" else "a")

    def test_author_funding_notes_are_not_part_of_the_article(self):
        from nodes import story_orchestrator as so

        assert so._extract_rss_fragment_text(
            '<p>Aging is shaped by genes.</p>\n<p class="fine-print"><em>'
            "<span>A. Author receives funding from NIH.</span></em></p>"
        ) == "Aging is shaped by genes."

    def test_a_story_listed_by_two_feeds_is_offered_once(self, monkeypatch):
        from nodes import story_orchestrator as so

        entries = [
            {"title": f"Story {index}", "summary": "summary",
             "published": "2026-12-30", "link": f"https://example.com/{index}"}
            for index in range(3)
        ]
        monkeypatch.setitem(sys.modules, "feedparser", types.SimpleNamespace(
            parse=lambda _document: types.SimpleNamespace(
                entries=entries, feed={"title": "Fixture Feed"})))
        monkeypatch.setattr(
            ff, "fetch_feed", lambda _url: types.SimpleNamespace(text="<rss/>"))
        monkeypatch.setattr(so, "SCIENCE_NEWS_FEEDS", [
            "https://example.com/all", "https://example.com/topic"])
        monkeypatch.setattr(so, "_load_news_history", lambda: set())
        monkeypatch.setattr(so, "_record_news_usage", lambda **_kwargs: None)
        fetched_links = []

        def fetch_article(link, timeout):
            fetched_links.append(link)
            return "article detail " * 40

        monkeypatch.setattr(so, "_fetch_full_article", fetch_article)
        so._fetch_science_news()

        assert sorted(fetched_links) == [
            f"https://example.com/{index}" for index in range(3)]

    def test_fetch_full_article_preserves_tail_past_12000_chars(
            self, monkeypatch):
        from nodes import story_orchestrator as so

        body = ("science detail " * 1000) + "TAIL_SENTINEL"
        monkeypatch.setattr(
            ff,
            "fetch_article",
            lambda *_args, **_kwargs: types.SimpleNamespace(
                text=f"<article><p>{body}</p></article>",
            ),
        )

        result = so._fetch_full_article("https://example.com/article")

        assert len(result) > 12000
        assert result.endswith("TAIL_SENTINEL")

    def test_body_rerank_preview_is_bounded_head_middle_tail(self):
        from nodes import story_orchestrator as so

        body = "HEAD_SENTINEL" + ("a" * 1000) + "MIDDLE_SENTINEL" + (
            "b" * 1000
        ) + "TAIL_SENTINEL"
        preview = so._body_rerank_preview(body)

        assert len(preview) <= 800
        assert "HEAD_SENTINEL" in preview
        assert "MIDDLE_SENTINEL" in preview
        assert "TAIL_SENTINEL" in preview
        assert so._body_rerank_preview("short") == "short"
        assert body.endswith("TAIL_SENTINEL")

    @pytest.mark.parametrize(
        "fragment,expected,_old_fused",
        _PRODUCTION_RSS_BLOCK_BOUNDARIES,
    )
    def test_production_block_boundaries_are_not_fused(
            self, fragment, expected, _old_fused):
        from nodes import story_orchestrator as so

        assert so._extract_rss_fragment_text(fragment) == expected

    @pytest.mark.parametrize(
        "fragment,expected",
        (
            pytest.param("H<sub>2</sub>O", "H2O", id="subscript"),
            pytest.param(
                "anti-<em>microbial</em>",
                "anti-microbial",
                id="emphasis",
            ),
        ),
    )
    def test_inline_tags_do_not_invent_spaces(self, fragment, expected):
        from nodes import story_orchestrator as so

        assert so._extract_rss_fragment_text(fragment) == expected

    def test_literal_html_entity_spelling_is_preserved(self):
        from nodes import story_orchestrator as so

        assert so._extract_rss_fragment_text(
            "<p>alpha&nbsp;beta</p>"
        ) == "alpha&nbsp;beta"

    @pytest.mark.parametrize(
        "fragment,expected",
        (
            pytest.param(
                "left<p-note>right</p-note>",
                "leftright",
                id="hyphenated-custom-tag",
            ),
            pytest.param(
                "left<p:note>right</p:note>",
                "leftright",
                id="namespaced-custom-tag",
            ),
            pytest.param(
                'left<P class="a>b">right</P>',
                "left right",
                id="block-attribute-containing-angle",
            ),
            pytest.param(
                'left<em title="a>b">right</em>',
                "leftright",
                id="inline-attribute-containing-angle",
            ),
            pytest.param(
                "left<br/>right",
                "left right",
                id="self-closing-break",
            ),
        ),
    )
    def test_only_exact_block_tags_create_spaces(self, fragment, expected):
        from nodes import story_orchestrator as so

        assert so._extract_rss_fragment_text(fragment) == expected

    @pytest.mark.parametrize(
        "fragment,_expected,old_fused",
        _PRODUCTION_RSS_BLOCK_BOUNDARIES,
    )
    def test_previous_tag_strip_fuses_each_production_boundary(
            self, fragment, _expected, old_fused):
        assert re.sub(r"<[^>]+>", "", fragment).strip() == old_fused

    def test_fetch_single_feed_calls_the_rss_fragment_extractor(
            self, monkeypatch):
        from nodes import story_orchestrator as so

        raw_fragment = (
            "<p>"
            + "A grounded science sentence with enough detail. " * 12
            + "what you're doing.</p><p>Let's see what follows.</p>"
        )
        expected = so._extract_rss_fragment_text(raw_fragment)
        assert len(expected) >= 400

        parsed_feed = types.SimpleNamespace(
            entries=[
                {
                    "title": "Boundary-aware source",
                    "content": [
                        {"value": None},
                        {"value": raw_fragment},
                    ],
                    "summary": "Summary <em>stays</em> on its existing path.",
                    "published": "2026-07-30",
                    "link": "",
                }
            ],
            feed={"title": "Fixture Feed"},
        )

        def parse_fetched_document(document):
            # Bytes in a stream: feedparser opens a plain string that is not
            # markup as a file or a URL (registry review, 2026-11-29).
            assert document.read() == b"<rss/>"
            return parsed_feed

        monkeypatch.setitem(
            sys.modules,
            "feedparser",
            types.SimpleNamespace(parse=parse_fetched_document),
        )
        monkeypatch.setattr(
            ff,
            "fetch_feed",
            lambda _url: types.SimpleNamespace(text="<rss/>"),
        )
        monkeypatch.setattr(
            so,
            "SCIENCE_NEWS_FEEDS",
            ["https://example.com/feed"],
        )
        monkeypatch.setattr(so, "_load_news_history", lambda: set())
        monkeypatch.setattr(
            so,
            "_record_news_usage",
            lambda **_kwargs: None,
        )
        real_extract = so._extract_rss_fragment_text
        seen = []

        def recording_extract(fragment):
            seen.append(fragment)
            return real_extract(fragment)

        monkeypatch.setattr(
            so,
            "_extract_rss_fragment_text",
            recording_extract,
        )

        chosen, = so._fetch_science_news()

        assert seen == [raw_fragment]
        assert chosen["rss_full"] == expected
        assert chosen["full_text"] == expected
        assert chosen["_body_source"] == "rss_full"
        assert chosen["_rss_content_index"] == 1
        assert chosen["_rss_content_count"] == 2
        assert chosen["summary"] == "Summary stays on its existing path."

    def test_existing_five_candidate_shortlist_fetches_every_link_even_with_rss(
            self, monkeypatch):
        from nodes import story_orchestrator as so

        entries = [
            {
                "title": f"Candidate {index}",
                "content": [{"value": "<p>" + ("rss detail " * 50) + "</p>"}],
                "summary": "summary",
                "published": "2026-07-30",
                "link": f"https://example.com/article-{index}",
            }
            for index in range(6)
        ]
        monkeypatch.setitem(
            sys.modules,
            "feedparser",
            types.SimpleNamespace(parse=lambda _document: types.SimpleNamespace(
                entries=entries, feed={"title": "Fixture Feed"},
            )),
        )
        monkeypatch.setattr(
            ff, "fetch_feed",
            lambda _url: types.SimpleNamespace(text="<rss/>"),
        )
        monkeypatch.setattr(
            so, "SCIENCE_NEWS_FEEDS", ["https://example.com/feed"],
        )
        monkeypatch.setattr(so.random, "shuffle", lambda _rows: None)
        monkeypatch.setattr(so, "_load_news_history", lambda: set())
        monkeypatch.setattr(so, "_record_news_usage", lambda **_kwargs: None)
        fetched_links = []

        def fetch_article(link, timeout):
            assert timeout == 5
            fetched_links.append(link)
            return "article detail " * 20

        monkeypatch.setattr(so, "_fetch_full_article", fetch_article)
        so._fetch_science_news()

        assert set(fetched_links) == {
            f"https://example.com/article-{index}" for index in range(5)
        }
        assert "https://example.com/article-5" not in fetched_links


# ---- scheme policy ---------------------------------------------------------

class TestSchemePolicy:
    @pytest.mark.parametrize("url", [
        "http://example.com/feed",
        "ftp://example.com/feed",
        "file:///etc/passwd",
        "//example.com/feed",
    ])
    def test_non_https_is_refused(self, url):
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed(url)
        assert caught.value.reason == "scheme"

    def test_plaintext_is_never_silently_upgraded(self):
        """An http:// row is an operator-visible defect, not something to fix
        behind their back."""
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("http://example.com/feed")
        assert "does not silently upgrade" in caught.value.detail

    def test_empty_url_is_refused(self):
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("   ")
        assert caught.value.reason == "empty_url"

    def test_https_without_a_host_is_refused(self):
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https:///nowhere")
        assert caught.value.reason == "no_host"


# ---- address policy --------------------------------------------------------

class TestAddressPolicy:
    @pytest.mark.parametrize("text,expected", [
        ("127.0.0.1", "loopback"),
        ("127.9.9.9", "loopback"),
        ("::1", "loopback"),
        ("::ffff:127.0.0.1", "loopback"),      # v4-mapped v6 is unwrapped first
        ("::ffff:10.0.0.1", "private"),
        ("10.1.2.3", "private"),
        ("172.16.0.1", "private"),
        ("192.168.1.1", "private"),
        ("169.254.169.254", "link-local"),     # the cloud metadata address
        ("fe80::1", "link-local"),
        ("224.0.0.1", "multicast"),
        ("0.0.0.0", "unspecified"),
        # Not caught by any named check above, and still not public: shared
        # address space (carrier NAT, mesh VPNs). Shipped unrefused through
        # 2.3.64.
        ("100.64.0.9", "not publicly routable"),
        ("100.127.255.254", "not publicly routable"),
        ("198.18.0.1", "private"),             # benchmarking block: already refused
        # NAT64 (64:ff9b::/96): the address it CARRIES is judged. On an
        # IPv6-only network with DNS64 every IPv4-only host resolves here, and
        # the standard library calls the whole prefix reserved -- every public
        # host was refused through 2.3.64.
        ("64:ff9b::808:808", ""),              # carries 8.8.8.8
        ("64:ff9b::5db8:d822", ""),            # carries 93.184.216.34
        ("64:ff9b::7f00:1", "loopback"),       # carries 127.0.0.1
        ("64:ff9b::a00:1", "private"),         # carries 10.0.0.1
        ("64:ff9b::a9fe:a9fe", "link-local"),  # carries 169.254.169.254
        ("8.8.8.8", ""),
        ("93.184.216.34", ""),
        ("2606:2800:220:1:248:1893:25c8:1946", ""),
    ])
    def test_reject_reason_table(self, text, expected):
        assert ff._reject_reason(ipaddress.ip_address(text)) == expected

    @pytest.mark.parametrize("url", [
        "https://127.0.0.1/feed",
        "https://10.0.0.5/feed",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/feed",
    ])
    def test_private_targets_are_REFUSED_not_unavailable(self, url):
        """The class matters: Refused is loud and terminal, Unavailable is a
        miss a caller may swallow. A private address must never be swallowed."""
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed(url)
        assert caught.value.reason == "blocked_address"

    def test_a_mixed_answer_is_refused(self, monkeypatch):
        """One public and one private answer for the same name is a rebinding
        shape; no legitimate feed needs it."""
        monkeypatch.setattr(ff.socket, "getaddrinfo", lambda *a, **k: [
            (2, 1, 6, "", ("93.184.216.34", 443)),
            (2, 1, 6, "", ("127.0.0.1", 443)),
        ])
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/feed")
        assert caught.value.reason == "blocked_address"

    def test_dns_failure_is_unavailable_not_refused(self, monkeypatch):
        def _boom(*_a, **_k):
            raise ff.socket.gaierror("name or service not known")
        monkeypatch.setattr(ff.socket, "getaddrinfo", _boom)
        monkeypatch.setattr(ff.time, "sleep", lambda _s: None)
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            ff.fetch_feed("https://example.invalid/feed")
        assert caught.value.reason == "dns"


# ---- content encoding ------------------------------------------------------

class TestContentEncoding:
    def test_identity_passes_through(self):
        assert ff._decode_content_encoding("u", b"body", "") == b"body"
        assert ff._decode_content_encoding("u", b"body", "identity") == b"body"

    def test_deflate_roundtrip(self):
        blob = zlib.compress(b"hello feed")
        assert ff._decode_content_encoding("u", blob, "deflate") == b"hello feed"

    def test_gzip_roundtrip(self):
        obj = zlib.compressobj(wbits=31)
        blob = obj.compress(b"hello feed") + obj.flush()
        assert ff._decode_content_encoding("u", blob, "gzip") == b"hello feed"

    def test_the_cap_is_on_DECODED_bytes(self):
        """2 MiB of gzip is not 2 MiB of feed. A small blob that expands past
        the cap is refused, which is the whole reason the cap is applied here
        and not only on the raw read."""
        blob = zlib.compress(b"x" * (ff.MAX_DECODED_BYTES + 4096))
        assert len(blob) < ff.MAX_DECODED_BYTES
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff._decode_content_encoding("u", blob, "deflate")
        assert caught.value.reason == "body_too_large"

    def test_unknown_encoding_is_refused(self):
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff._decode_content_encoding("u", b"...", "br")
        assert caught.value.reason == "content_encoding"


# ---- charset ---------------------------------------------------------------

class TestCharset:
    def test_header_charset_wins(self):
        assert ff._detect_charset(b"<rss/>", "utf-16", "application/xml") == "utf-16"

    def test_bom_beats_the_declaration(self):
        assert ff._detect_charset(
            b"\xef\xbb\xbf<rss/>", "", "application/xml") == "utf-8-sig"

    def test_xml_declaration_is_read(self):
        raw = b"<?xml version='1.0' encoding='iso-8859-1'?><rss/>"
        assert ff._detect_charset(raw, "", "application/xml") == "iso-8859-1"

    def test_meta_charset_is_read_for_html(self):
        raw = b'<html><head><meta charset="windows-1252">'
        assert ff._detect_charset(raw, "", "text/html") == "windows-1252"

    def test_default_is_utf8(self):
        assert ff._detect_charset(b"<rss/>", "", "application/xml") == "utf-8"

    def test_bad_bytes_fall_back_loudly_not_silently(self, caplog):
        text, used = ff._decode_text("https://x/y", b"\xff\xfe ok", "utf-8")
        assert used == "utf-8/replace"
        assert "�" in text
        assert any("falling back" in r.message or "falling back" in r.getMessage()
                   for r in caplog.records)


# ---- the deadline ----------------------------------------------------------

class TestDeadline:
    def test_a_spent_deadline_refuses_to_hand_out_a_slice(self):
        deadline = ff._Deadline("https://x/y", 0.0)
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            deadline.slice_for(5.0)
        assert caught.value.reason == "deadline"

    def test_deadline_exhaustion_is_not_retryable(self):
        """Re-sending after the budget is gone burns what is left to learn what
        we already know."""
        deadline = ff._Deadline("https://x/y", 0.0)
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            deadline.slice_for(5.0)
        assert caught.value.retryable is False

    def test_a_slice_never_exceeds_what_is_left(self):
        deadline = ff._Deadline("https://x/y", 0.25)
        assert deadline.slice_for(ff.READ_TIMEOUT_S) <= 0.25

    def test_caller_budget_cannot_exceed_the_module_ceiling(self, transport):
        transport.script = [_FakeResponse(200, b"<rss/>")]
        doc = ff.fetch_feed("https://example.com/f", deadline_s=9999)
        assert doc.elapsed_s < ff.TOTAL_DEADLINE_S


# ---- status, redirects, media type, size -----------------------------------

class TestBoundedRequest:
    def test_a_feed_comes_back_decoded(self, transport):
        transport.script = [_FakeResponse(
            200, b"<?xml version='1.0'?><rss><channel/></rss>")]
        doc = ff.fetch_feed("https://example.com/feed")
        assert doc.text.startswith("<?xml")
        assert doc.media_type == "application/rss+xml"
        assert doc.redirects == 0
        assert doc.final_url == "https://example.com/feed"

    def test_default_user_agent_is_the_one_that_shipped(self, transport):
        """Several publishers 403 an unfamiliar agent, so this string is live
        behaviour, not decoration."""
        transport.script = [_FakeResponse(200, b"<rss/>")]
        ff.fetch_feed("https://example.com/feed")
        assert transport.log[0][2]["User-Agent"] == ff.DEFAULT_USER_AGENT
        assert transport.log[0][2]["Accept-Encoding"] == "identity"

    def test_html_served_as_a_feed_is_refused(self, transport):
        transport.script = [_FakeResponse(200, b"<html/>",
                                          content_type="text/html")]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/feed")
        assert caught.value.reason == "media_type"

    def test_a_feed_served_as_an_article_is_refused(self, transport):
        transport.script = [_FakeResponse(200, b"<rss/>",
                                          content_type="application/rss+xml")]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_article("https://example.com/story")
        assert caught.value.reason == "media_type"

    def test_any_plus_xml_subtype_counts_as_a_feed(self, transport):
        transport.script = [_FakeResponse(
            200, b"<feed/>", content_type="application/vendor.thing+xml")]
        assert ff.fetch_feed("https://example.com/feed").text == "<feed/>"

    def test_xhtml_counts_as_an_article(self, transport):
        transport.script = [_FakeResponse(
            200, b"<html/>", content_type="application/xhtml+xml")]
        assert ff.fetch_article("https://example.com/story").text == "<html/>"

    def test_a_missing_content_type_is_refused(self, transport):
        transport.script = [_FakeResponse(200, b"<rss/>", content_type=None)]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/feed")
        assert caught.value.reason == "media_type"

    def test_redirects_are_followed_up_to_the_cap(self, transport):
        transport.script = [
            _FakeResponse(301, headers={"Location": "https://example.com/b"}),
            _FakeResponse(302, headers={"Location": "/c"}),
            _FakeResponse(200, b"<rss/>"),
        ]
        doc = ff.fetch_feed("https://example.com/a")
        assert doc.redirects == 2
        assert doc.final_url == "https://example.com/c"

    def test_too_many_redirects_is_refused(self, transport):
        transport.script = [
            _FakeResponse(301, headers={"Location": f"https://example.com/{n}"})
            for n in range(ff.MAX_REDIRECTS + 1)
        ]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/a")
        assert caught.value.reason == "too_many_redirects"

    def test_a_redirect_into_plaintext_is_refused(self, transport):
        transport.script = [
            _FakeResponse(302, headers={"Location": "http://example.com/b"})]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/a")
        assert caught.value.reason == "scheme"

    def test_a_redirect_into_the_private_network_is_refused(self, monkeypatch,
                                                            transport):
        """The check runs on EVERY hop, not just the first. This is the exact
        shape the old requests.get had no defence against."""
        monkeypatch.setattr(ff, "_resolve_public", _real_resolve_public)
        transport.script = [
            _FakeResponse(302, headers={"Location": "https://127.0.0.1/b"})]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/a")
        assert caught.value.reason == "blocked_address"
        assert len(transport.log) == 1   # refused before the second request

    def test_a_redirect_without_a_location_is_unavailable(self, transport):
        transport.script = [_FakeResponse(302)]
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            ff.fetch_feed("https://example.com/a")
        assert caught.value.reason == "redirect"

    def test_an_oversize_body_is_refused_during_the_read(self, transport):
        transport.script = [_FakeResponse(
            200, b"x" * (ff.MAX_DECODED_BYTES + 1))]
        with pytest.raises(ff.FeedFetchRefused) as caught:
            ff.fetch_feed("https://example.com/feed")
        assert caught.value.reason == "body_too_large"

    def test_a_body_exactly_at_the_cap_is_allowed(self, transport):
        transport.script = [_FakeResponse(200, b"x" * ff.MAX_DECODED_BYTES)]
        doc = ff.fetch_feed("https://example.com/feed")
        assert doc.byte_count == ff.MAX_DECODED_BYTES

    def test_a_404_is_settled_and_tried_once(self, transport):
        transport.script = [_FakeResponse(404, reason="Not Found")]
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            ff.fetch_feed("https://example.com/gone")
        assert caught.value.retryable is False
        assert len(transport.log) == 1

    def test_a_503_is_retried_exactly_MAX_RETRIES_times(self, transport):
        transport.script = [_FakeResponse(503, reason="Unavailable")
                            for _ in range(ff.MAX_RETRIES + 1)]
        with pytest.raises(ff.FeedFetchUnavailable) as caught:
            ff.fetch_feed("https://example.com/flaky")
        assert caught.value.retryable is True
        assert len(transport.log) == ff.MAX_RETRIES + 1

    def test_a_retry_can_succeed(self, transport):
        transport.script = [_FakeResponse(503), _FakeResponse(200, b"<rss/>")]
        assert ff.fetch_feed("https://example.com/flaky").text == "<rss/>"

    def test_a_tripped_bound_is_never_retried(self, transport):
        transport.script = [_FakeResponse(200, b"<html/>",
                                          content_type="text/html")]
        with pytest.raises(ff.FeedFetchRefused):
            ff.fetch_feed("https://example.com/feed")
        assert len(transport.log) == 1

    def test_header_charset_is_honoured_end_to_end(self, transport):
        transport.script = [_FakeResponse(
            200, "<rss>café</rss>".encode("iso-8859-1"),
            content_type="application/rss+xml; charset=iso-8859-1")]
        doc = ff.fetch_feed("https://example.com/feed")
        assert "café" in doc.text
        assert doc.encoding == "iso-8859-1"


_real_resolve_public = ff._resolve_public


# ---- the bounds themselves -------------------------------------------------

class TestTheBoundsAreWhatTheOperatorSpecified:
    """A guard against a later edit quietly loosening a number. Each of these
    was specified by the operator for wave 5; changing one is a decision, not
    a tidy-up."""

    def test_the_numbers(self):
        assert ff.ALLOWED_SCHEME == "https"
        assert ff.CONNECT_TIMEOUT_S == 5.0
        assert ff.READ_TIMEOUT_S == 10.0
        assert ff.MAX_REDIRECTS == 3
        assert ff.MAX_DECODED_BYTES == 2 * 1024 * 1024
        assert ff.MAX_RETRIES == 2
        assert ff.TOTAL_DEADLINE_S == 25.0

    def test_the_seam_is_stdlib_only(self):
        """A client bundle must be able to import the seam without adding a
        dependency, and activation must not drag in requests or feedparser."""
        tree = ast.parse(
            (REPO / "nodes" / "_otr_feed_fetch.py").read_text(encoding="utf-8"))
        third_party = {"requests", "feedparser", "bs4", "httpx", "torch",
                       "transformers", "numpy"}
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                seen |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                seen.add((node.module or "").split(".")[0])
        assert not (seen & third_party), f"non-stdlib import: {seen & third_party}"


# ---- the r3 finding, made machine-checkable --------------------------------

class TestEveryHopRoutesThroughTheSeam:
    """Network hardening is NOT inherited. Each hop has to be wired on purpose,
    so each hop gets a test that fails if it grows its own fetch again."""

    def test_the_article_hop_no_longer_calls_requests(self):
        tree = _tree("story_orchestrator.py")
        assert not _method_calls(tree, "requests", "get")
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import)
                    and any(a.name == "requests" for a in n.names)]
        assert _plain_calls(tree, "fetch_article"), "the seam is not wired in"

    def test_the_feed_hop_hands_feedparser_a_document_never_a_url(self):
        """feedparser.parse(url) does its own unbounded urllib fetch. Every
        call must receive text that already came through the seam."""
        tree = _tree("story_orchestrator.py")
        parses = _method_calls(tree, "feedparser", "parse")
        assert parses, "the feed hop still has to parse a feed"
        for call in parses:
            source = ast.unparse(call.args[0])
            assert source.startswith("io.BytesIO(") and ".text.encode(" in source, (
                "feedparser must get the seam-fetched text as bytes")

    def test_the_feed_hop_no_longer_sets_a_process_global_timeout(self):
        """setdefaulttimeout is process-global; a ~30-wide pool raced it, so it
        was never the per-feed timeout it looked like."""
        tree = _tree("story_orchestrator.py")
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute)
                    and n.attr == "setdefaulttimeout"]

    def test_the_media_archive_hop_routes_urls_through_the_seam(self):
        tree = _tree("_otr_media_archive_sources.py")
        assert _plain_calls(tree, "looks_like_url")
        assert _plain_calls(tree, "fetch_feed")
        for call in _method_calls(tree, "feedparser", "parse"):
            source = ast.unparse(call.args[0])
            assert source.startswith("io.BytesIO(") and "document" in source, (
                "feedparser must parse the resolved document, as bytes")

    def test_media_archive_still_parses_an_inline_document_without_fetching(
            self, monkeypatch):
        """A document is not a URL: passing raw XML must never touch the seam."""
        from nodes import _otr_media_archive_sources as mas

        def _forbidden(*_a, **_k):
            raise AssertionError("an inline document must not be fetched")

        monkeypatch.setattr(ff, "fetch_feed", _forbidden)
        rows = mas.parse_media_archive_feed(
            "<?xml version='1.0'?><rss version='2.0'><channel>"
            "<title>Archive</title><item><title>A 1948 transcription disc</title>"
            "<description>Body text for the entry.</description>"
            "<link>https://example.com/a</link></item></channel></rss>")
        assert rows and rows[0]["headline"]

    def test_media_archive_refuses_a_plaintext_feed_url_loudly(self):
        """Not wrapped in MediaArchiveSourceError on purpose: the caller
        collects that error per feed and moves on, which would hide the defect
        whenever another feed happened to work."""
        from nodes import _otr_media_archive_sources as mas
        with pytest.raises(ff.FeedFetchRefused) as caught:
            mas.parse_media_archive_feed("http://example.com/feed")
        assert caught.value.reason == "scheme"

    def test_shipped_feed_lists_are_all_https(self):
        """Every shipped feed must satisfy the policy the seam now enforces --
        otherwise wave 5 turns a working lane into a loud failure."""
        from nodes import _otr_media_archive_sources as mas
        from nodes import story_orchestrator as so
        for url in mas.DEFAULT_MEDIA_ARCHIVE_FEEDS:
            assert url.startswith("https://"), url
        for url in so.SCIENCE_NEWS_FEEDS:
            assert url.startswith("https://"), url
