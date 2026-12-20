"""Rate-limited, robots-aware HTML and sitemap collection."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from ..readers.parsers.html_reader import HtmlParser
from ..readers.text_extractor import extract_text


LOGGER = logging.getLogger("data_engine.web_crawler")
USER_AGENT = "GPTDataCollector/1.0 (respectful public-data collection)"


class HttpClient:
    def __init__(self, delay: float = 1.0, retries: int = 3, timeout: float = 30.0) -> None:
        self.delay = max(0.0, delay)
        self.retries = max(0, retries)
        self.timeout = timeout
        self._last_request: dict[str, float] = {}

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
    ) -> tuple[bytes, str, str]:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Only public HTTP(S) URLs are supported: {url}")
        host = parsed.hostname.lower()
        for attempt in range(self.retries + 1):
            elapsed = time.monotonic() - self._last_request.get(host, 0)
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            request = Request(
                url,
                data=data,
                headers={"User-Agent": USER_AGENT, **(headers or {})},
                method=method,
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = (
                        response.read(),
                        response.headers.get("Content-Type", ""),
                        response.geturl(),
                    )
                self._last_request[host] = time.monotonic()
                return result
            except HTTPError as exc:
                self._last_request[host] = time.monotonic()
                if exc.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == self.retries:
                    raise
                retry_after = exc.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else 2**attempt
                except (TypeError, ValueError):
                    try:
                        wait = max(
                            0.0,
                            (
                                parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)
                            ).total_seconds(),
                        )
                    except (TypeError, ValueError):
                        wait = 2**attempt
                time.sleep(min(wait, 60.0))
            except URLError:
                self._last_request[host] = time.monotonic()
                if attempt == self.retries:
                    raise
                time.sleep(min(2**attempt, 60.0))
        raise RuntimeError(f"Could not fetch {url}")

    def get(
        self,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> tuple[bytes, str, str]:
        return self.request("GET", url, headers)


def crawl_site(
    url: str,
    client: HttpClient,
    pages: int = 1,
    headers: dict[str, str] | None = None,
    sitemap: bool = False,
) -> Iterator[dict[str, Any]]:
    origin = urlparse(url)
    if origin.scheme not in {"http", "https"} or not origin.hostname:
        raise ValueError(f"Only public HTTP(S) URLs are supported: {url}")
    base_host = origin.hostname.lower()
    robots: dict[str, RobotFileParser] = {}

    def can_fetch(candidate: str) -> bool:
        parsed = urlparse(candidate)
        if parsed.hostname != base_host:
            return False
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        if robots_url not in robots:
            parser = RobotFileParser(robots_url)
            try:
                body, _, _ = client.get(robots_url)
            except (HTTPError, URLError):
                LOGGER.warning("Could not read robots.txt at %s; skipping crawl", robots_url)
                return False
            parser.parse(body.decode("utf-8", errors="replace").splitlines())
            robots[robots_url] = parser
        return robots[robots_url].can_fetch(USER_AGENT, candidate)

    if sitemap:
        if not can_fetch(url):
            return
        sitemap_payload, _, _ = client.get(url, headers)
        sitemap_root = ET.fromstring(sitemap_payload)
        queue = [
            node.text.strip()
            for node in sitemap_root.iter()
            if node.tag.split("}")[-1].lower() == "loc" and node.text
        ]
    else:
        queue = [url]

    seen: set[str] = set()
    while queue and len(seen) < pages:
        current = queue.pop(0)
        if current in seen or not can_fetch(current):
            continue
        payload, _, final_url = client.get(current, headers)
        seen.add(current)
        parser = HtmlParser()
        parser.feed(payload.decode("utf-8", errors="replace"))
        record = parser.record(final_url)
        if extract_text(record):
            yield record
        if not sitemap:
            for link in parser.links:
                target = urljoin(final_url, link).split("#", 1)[0]
                if urlparse(target).hostname == base_host and target not in seen:
                    queue.append(target)
