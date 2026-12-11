"""The agent's tools: free, key-less sources of evidence.

Every tool returns plain JSON-serialisable data. Failures raise ToolError; the
harness decides how a failure is reported to the model and to the trace.
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, urlparse

import requests

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 odds-desk/0.1"
}
TIMEOUT = 15


class ToolError(Exception):
    """A tool could not do its job. `kind` is a short, stable code."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def _get(url: str, **kwargs) -> requests.Response:
    try:
        response = requests.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT, **kwargs)
    except requests.Timeout as exc:
        raise ToolError("timeout", f"timed out after {TIMEOUT}s") from exc
    except requests.RequestException as exc:
        raise ToolError("network", type(exc).__name__) from exc
    if response.status_code >= 400:
        raise ToolError(f"http_{response.status_code}", f"HTTP {response.status_code}")
    return response


# --------------------------------------------------------------------------- #
# search_news
# --------------------------------------------------------------------------- #

def _age_days(published: datetime | None) -> int | None:
    if published is None:
        return None
    return max(0, (datetime.now(timezone.utc) - published).days)


def parse_news_rss(xml_bytes: bytes, limit: int) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    items = []
    for item in root.iter("item"):
        title = html.unescape(item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        source = (item.findtext("source") or "").strip()
        published = None
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            pass
        if source and title.endswith(" - " + source):
            title = title[: -len(" - " + source)]
        items.append(
            {
                "title": title,
                "source": source,
                "published": published.date().isoformat() if published else None,
                "age_days": _age_days(published),
                "url": link,
            }
        )
    items.sort(key=lambda entry: entry["age_days"] if entry["age_days"] is not None else 10**6)
    return items[:limit]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_bing_rss(xml_bytes: bytes, limit: int) -> list[dict]:
    """Bing News RSS: each link wraps the publisher's own URL, and items carry
    a one-sentence description."""
    root = ET.fromstring(xml_bytes)
    items = []
    for item in root.iter("item"):
        link = (item.findtext("link") or "").strip()
        wrapped = parse_qs(urlparse(link).query).get("url")
        source = next((child.text or "" for child in item if _local_name(child.tag) == "source"), "")
        published = None
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            pass
        snippet = re.sub(r"\s+", " ", html.unescape(item.findtext("description") or "")).strip()
        items.append(
            {
                "title": html.unescape(item.findtext("title") or "").strip(),
                "source": source.strip(),
                "published": published.date().isoformat() if published else None,
                "age_days": _age_days(published),
                "snippet": snippet[:220],
                "url": wrapped[0] if wrapped else link,
            }
        )
    items.sort(key=lambda entry: entry["age_days"] if entry["age_days"] is not None else 10**6)
    return items[:limit]


def _fetch_feed(url: str, parse, limit: int) -> list[dict]:
    response = _get(url)
    try:
        return parse(response.content, limit)
    except ET.ParseError as exc:
        raise ToolError("bad_feed", "news feed was not valid XML") from exc


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())[:40]


def search_news(query: str, limit: int = 8, source: str = "google") -> list[dict]:
    """Recent news headlines for a query.

    `google` is Google News RSS: many results, but every link is an opaque
    news.google.com redirect (about 250 characters) that a plain HTTP fetch
    cannot follow.
    `mixed` asks Bing News RSS first, which gives publisher URLs and a
    one-sentence snippet but fewer results, then fills the remaining places
    with Google headlines whose unreadable links are left out.
    """
    google_url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-US&gl=US&ceid=US:en"
    if source != "mixed":
        return _fetch_feed(google_url, parse_news_rss, limit)

    bing_url = "https://www.bing.com/news/search?q=" + quote_plus(query) + "&format=rss&setlang=en-US&cc=US"
    errors: list[ToolError] = []
    items: list[dict] = []
    try:
        items = _fetch_feed(bing_url, parse_bing_rss, limit)
    except ToolError as error:
        errors.append(error)
    if len(items) < limit:
        try:
            headlines = _fetch_feed(google_url, parse_news_rss, limit)
        except ToolError as error:
            errors.append(error)
            headlines = []
        seen = {_title_key(item["title"]) for item in items}
        for headline in headlines:
            if len(items) >= limit:
                break
            if _title_key(headline["title"]) in seen:
                continue
            headline.pop("url")  # a redirect the agent cannot read; not worth the tokens
            items.append(headline)
    if not items and len(errors) == 2:
        raise errors[0]
    return items


# --------------------------------------------------------------------------- #
# search_markets
# --------------------------------------------------------------------------- #

def parse_markets(payload: list, limit: int) -> list[dict]:
    markets = []
    for market in payload:
        if market.get("outcomeType") != "BINARY" or market.get("isResolved"):
            continue
        close = market.get("closeTime")
        markets.append(
            {
                "question": market.get("question"),
                "probability": round(float(market.get("probability", 0)), 3),
                "traders": market.get("uniqueBettorCount"),
                "closes": datetime.fromtimestamp(close / 1000, timezone.utc).date().isoformat()
                if close and close < 4e12
                else None,
                "url": market.get("url"),
            }
        )
    return markets[:limit]


def search_markets(query: str, limit: int = 5) -> list[dict]:
    """Open prediction markets related to a query (Manifold Markets)."""
    response = _get(
        "https://api.manifold.markets/v0/search-markets",
        params={"term": query, "limit": 15, "filter": "open", "contractType": "BINARY", "sort": "score"},
    )
    try:
        return parse_markets(response.json(), limit)
    except ValueError as exc:
        raise ToolError("bad_json", "market search did not return JSON") from exc


# --------------------------------------------------------------------------- #
# read_page
# --------------------------------------------------------------------------- #

class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "article", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


def html_to_text(markup: str) -> tuple[str, str]:
    """Return (title, readable text) for an HTML document."""
    parser = _TextExtractor()
    parser.feed(markup)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return parser.title.strip(), text


def unreadable_reason(url: str) -> str | None:
    """Why a URL is known not to be readable with a plain fetch, if it is."""
    host = (urlparse(url).hostname or "").lower()
    if host == "news.google.com":
        return "Google News links are redirect pages with no article text; use the publisher's own URL"
    return None


def read_page(url: str, max_chars: int = 20000, min_chars: int = 0) -> dict:
    """Fetch a web page and return its readable text.

    With `min_chars`, a page that yields less text than that (a redirect
    shell, a consent wall, a JavaScript-only page) is a failure, not a result.
    """
    if urlparse(url).scheme not in ("http", "https"):
        raise ToolError("bad_url", "url must start with http:// or https://")
    response = _get(url)
    content_type = response.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        raise ToolError("not_html", f"unsupported content type {content_type or 'unknown'}")
    title, text = html_to_text(response.text)
    if len(text) < min_chars:
        raise ToolError("empty_page", f"page loaded but had only {len(text)} characters of text")
    return {
        "url": response.url,
        "title": title,
        "chars": len(text),
        "truncated": len(text) > max_chars,
        "text": text[:max_chars],
    }
