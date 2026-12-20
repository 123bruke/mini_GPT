"""HTML text, link, and common metadata extraction."""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any

from ...readers.text_extractor import normalize_text


class HtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self.metadata: dict[str, str] = {}
        self._ignored_depth = 0
        self._inside_title = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.lower(): value for key, value in attrs if value is not None}
        if tag in {"script", "style", "noscript", "svg", "template"}:
            self._ignored_depth += 1
        if tag == "title":
            self._inside_title = True
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])
        if tag == "meta":
            key = (
                attributes.get("name")
                or attributes.get("property")
                or attributes.get("http-equiv")
                or ""
            ).lower()
            content = normalize_text(attributes.get("content", ""))
            if key and content:
                self.metadata[key] = content

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._inside_title = False
        if tag in {"script", "style", "noscript", "svg", "template"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._inside_title:
            self._title_parts.append(text)
        elif not self._ignored_depth:
            self.parts.append(text)

    def record(self, url: str = "") -> dict[str, Any]:
        record: dict[str, Any] = {"text": normalize_text(" ".join(self.parts)), "url": url}
        values = {
            "title": normalize_text(" ".join(self._title_parts)) or self.metadata.get("og:title"),
            "author": self.metadata.get("author") or self.metadata.get("article:author"),
            "date": (
                self.metadata.get("article:published_time")
                or self.metadata.get("date")
                or self.metadata.get("dc.date")
            ),
            "license": self.metadata.get("license") or self.metadata.get("dc.rights"),
        }
        record.update({key: value for key, value in values.items() if value})
        return record


def parse_html(payload: bytes | str, url: str = "") -> dict[str, Any]:
    parser = HtmlParser()
    parser.feed(payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload)
    return parser.record(url)
