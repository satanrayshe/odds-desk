import pytest

from oddsdesk import tools

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Old story - Wire</title><link>https://example.com/old</link>
<pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate><source>Wire</source></item>
<item><title>Fresh &amp; new - Daily</title><link>https://example.com/new</link>
<pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate><source>Daily</source></item>
<item><title>No date</title><link>https://example.com/nodate</link></item>
</channel></rss>"""


def test_news_newest_first_and_source_stripped():
    items = tools.parse_news_rss(RSS, limit=5)
    assert [item["title"] for item in items] == ["Fresh & new", "Old story", "No date"]
    assert items[0]["source"] == "Daily"
    assert items[0]["published"] == "2026-12-01"
    assert items[2]["published"] is None


def test_news_limit():
    assert len(tools.parse_news_rss(RSS, limit=1)) == 1


def test_markets_keeps_open_binary_only():
    payload = [
        {"question": "A?", "outcomeType": "BINARY", "probability": 0.4212, "uniqueBettorCount": 9, "closeTime": 1798675200000, "url": "u"},
        {"question": "B?", "outcomeType": "MULTIPLE_CHOICE"},
        {"question": "C?", "outcomeType": "BINARY", "isResolved": True, "probability": 1},
    ]
    markets = tools.parse_markets(payload, limit=5)
    assert len(markets) == 1
    assert markets[0]["probability"] == 0.421
    assert markets[0]["closes"] == "2026-12-31"


def test_html_to_text_drops_scripts_and_nav():
    title, text = tools.html_to_text(
        "<html><head><title>T</title><script>var x=1</script></head>"
        "<body><nav>Menu</nav><p>Hello   world</p><p>Second</p><footer>Foot</footer></body></html>"
    )
    assert title == "T"
    assert text == "Hello world\nSecond"


def test_read_page_rejects_non_http():
    with pytest.raises(tools.ToolError) as info:
        tools.read_page("file:///etc/passwd")
    assert info.value.kind == "bad_url"


BING = b"""<?xml version="1.0"?><rss xmlns:News="https://www.bing.com/news/search"><channel>
<item><title>Deal &amp; done</title>
<link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;aid=&amp;url=https%3a%2f%2fpaper.example%2fstory%3fid%3d7&amp;c=1</link>
<description>First  sentence.
Second.</description><pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate><News:Source>Paper</News:Source></item>
</channel></rss>"""


def test_bing_items_carry_publisher_url_and_snippet():
    (item,) = tools.parse_bing_rss(BING, limit=5)
    assert item["url"] == "https://paper.example/story?id=7"
    assert item["source"] == "Paper"
    assert item["title"] == "Deal & done"
    assert item["snippet"] == "First sentence. Second."


def test_google_news_links_are_known_unreadable():
    assert tools.unreadable_reason("https://news.google.com/rss/articles/CBMi?oc=5")
    assert tools.unreadable_reason("https://paper.example/story") is None


def test_read_page_empty_text_is_a_failure_when_min_chars_set(monkeypatch):
    class Response:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = "<html><head><title>Google News</title></head><body><script>go()</script></body></html>"
        url = "https://news.google.com/rss/articles/x"

    monkeypatch.setattr(tools.requests, "get", lambda *args, **kwargs: Response())
    assert tools.read_page("https://news.google.com/rss/articles/x")["chars"] == 0
    with pytest.raises(tools.ToolError) as info:
        tools.read_page("https://news.google.com/rss/articles/x", min_chars=200)
    assert info.value.kind == "empty_page"


def test_mixed_news_puts_readable_results_first_and_drops_redirect_links(monkeypatch):
    class Response:
        status_code = 200

        def __init__(self, content):
            self.content = content

    def fake_get(url, **kwargs):
        return Response(BING if "bing.com" in url else RSS)

    monkeypatch.setattr(tools.requests, "get", fake_get)
    items = tools.search_news("x", limit=3, source="mixed")
    assert [item["title"] for item in items] == ["Deal & done", "Fresh & new", "Old story"]
    assert items[0]["url"] == "https://paper.example/story?id=7"
    assert "url" not in items[1] and "url" not in items[2]


def test_mixed_news_survives_one_feed_failing(monkeypatch):
    class Response:
        def __init__(self, status_code, content=b""):
            self.status_code, self.content = status_code, content

    monkeypatch.setattr(
        tools.requests, "get", lambda url, **kwargs: Response(500) if "bing.com" in url else Response(200, RSS)
    )
    assert len(tools.search_news("x", limit=2, source="mixed")) == 2
    monkeypatch.setattr(tools.requests, "get", lambda url, **kwargs: Response(500))
    with pytest.raises(tools.ToolError):
        tools.search_news("x", source="mixed")
